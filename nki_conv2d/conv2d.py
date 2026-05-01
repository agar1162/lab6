import os
import numpy as np
import math

import neuronxcc.nki as nki
import neuronxcc.nki.language as nl
import neuronxcc.nki.isa as nisa
from neuronxcc.nki import baremetal

os.environ["NEURON_FRAMEWORK_DEBUG"] = "1"
os.environ["NEURON_CC_FLAGS"]= " --disable-dge "

"""
Performs a 2D convolution operation using NKI.
Args:
    X: Input tensor of shape (batch_size, in_channels, input_height, input_width).
    W: Weight tensor of shape (out_channels, in_channels, filter_height, filter_width).
    bias: Bias tensor of shape (out_channels).
Returns:
    out_tensor: The result of the 2D convolution operation, with shape 
                (batch_size, out_channels, output_height, output_width).
Note:
    For ease of implementation, you can expect the inputs to abide by the following restrictions
    - filter_height == filter_width
    - input_channels % 128 == 0
    - output_channels % 128 == 0
    - output_width * output_height % 512 == 0
"""
@nki.jit
def conv2d_nki(X, W, bias):
    batch_size, in_channels, input_height, input_width = X.shape
    out_channels, _, filter_height, filter_width = W.shape
    
    out_height = input_height - filter_height + 1
    out_width = input_width - filter_width + 1

    assert filter_height == filter_width, "Filter height must be equal to filter width"
    assert in_channels % 128 == 0, "Input channels must be divisible by 128"
    assert out_channels % 128 == 0, "Output channels must be divisible by 128"
    assert out_width * out_height % 512 == 0, "Output width * output height must be divisible by 512"

    # Initialize output array
    X_out = nl.ndarray(
        shape=(batch_size, out_channels, out_height, out_width),
        dtype=X.dtype,
        buffer=nl.hbm,
    )

    c_in_tile  = 128
    c_out_tile = 128
    f_tile     = 512
    
    rows_per_f = f_tile // out_width
    n_f_tiles  = out_height // rows_per_f

    n_tiles_c_in  = in_channels  // c_in_tile
    n_tiles_c_out = out_channels // c_out_tile

    # Load in the weights into the SBUF, aranged for matmuls
    w = nl.ndarray(
        shape=(c_in_tile, c_out_tile, n_tiles_c_out, n_tiles_c_in, filter_height, filter_width),
        dtype=W.dtype,
        buffer=nl.sbuf,
    )
    for c_out_tile_idx in nl.affine_range(n_tiles_c_out):
        for c_in_tile_idx in nl.affine_range(n_tiles_c_in):
            for i in nl.affine_range(filter_height):
                for j in nl.affine_range(filter_width):
                    # 1. Load the weight tile for the current input and output channel tiles idx and filter position
                    # 2. Store it in the w array at the correct location and orientation
                    # YOUR CODE HERE
                    co_base = c_out_tile_idx * c_out_tile
                    ci_base = c_in_tile_idx  * c_in_tile
                    w_co_ci = nl.ndarray((c_out_tile, c_in_tile), dtype=W.dtype, buffer=nl.sbuf)
                    nisa.dma_copy(
                        dst=w_co_ci,
                        src=W[co_base + nl.arange(c_out_tile)[:, None],
                              ci_base + nl.arange(c_in_tile)[None, :],
                              i, j],
                    )
                    w[:, :, c_out_tile_idx, c_in_tile_idx, i, j] = nisa.nc_transpose(w_co_ci)


    # Process the images one-by-one
    for img in nl.affine_range(batch_size):
        # Process each output channel tile
        for c_out_tile_idx in nl.affine_range(n_tiles_c_out):
            # Convolve: for each output row, convolve over the input channel tiles and filter positions
            co_base = c_out_tile_idx * c_out_tile

            for f_tile_idx in nl.affine_range(n_f_tiles):
                # Assign PSUM buffer to accumulate output row
                # YOUR CODE HERE
                row_base = f_tile_idx * rows_per_f

                acc = nl.zeros(
                    (c_out_tile, f_tile),
                    dtype=nl.float32,
                    buffer=nl.psum,
                )

                # Loop over the input channel tiles and filter positions, accumulating the output row
                for c_in_tile_idx in nl.affine_range(n_tiles_c_in):
                    ci_base = c_in_tile_idx * c_in_tile

                    for fi in nl.affine_range(filter_height):
                        for fj in nl.affine_range(filter_width):
                            # 1. Select the weight tile for the current input and output channel tiles idx and filter position
                            # 2. Load the input tile for the current input channel tile idx, output row, filter position
                            # 3. Matmul the weight tile and input tile, and accumulate the result in row_out
                            # YOUR CODE HERE
                            w_tile = w[:, :, c_out_tile_idx, c_in_tile_idx, fi, fj]

                            x_block = nl.ndarray(
                                (c_in_tile, f_tile), dtype=X.dtype, buffer=nl.sbuf
                            )
                            for r in nl.static_range(rows_per_f):
                                x_row = nl.load(
                                    X[img,
                                      ci_base + nl.arange(c_in_tile)[:, None],
                                      row_base + r + fi,
                                      fj + nl.arange(out_width)[None, :]]
                                )

                                x_block[:, r*out_width : (r+1)*out_width] = x_row

                            acc += nisa.nc_matmul(w_tile, x_block)


                # Load and add the bias to the row_out based on the current output channel tile idx
                # YOUR CODE HERE
                out_sbuf  = nl.copy(acc, dtype=X.dtype)
                bias_tile = nl.load(bias[co_base + nl.arange(c_out_tile)[:, None]])
                out_sbuf  = out_sbuf + bias_tile


                # Store the output  
                # YOUR CODE HERE
                for r in nl.static_range(rows_per_f):
                    nl.store(
                        X_out[img,
                              co_base + nl.arange(c_out_tile)[:, None],
                              row_base + r,
                              nl.arange(out_width)[None, :]],
                        value=out_sbuf[:, r*out_width : (r+1)*out_width],
                    )


    return X_out