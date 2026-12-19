module streaming_block_ffn #(
    parameter integer WIDTH = 18,
    parameter integer FRAC_BITS = 12,
    parameter integer SIZE = 64,
    parameter integer FC_OUT = 256,
    parameter integer PROJ_OUT = SIZE,
    parameter integer EPSILON_RAW = 1,
    parameter LN_WEIGHTS_FILE = "ln_weights.mem",
    parameter LN_BIASES_FILE = "ln_biases.mem",
    parameter FFN_WEIGHTS_FILE = "ffn_weights.mem",
    parameter FFN_BIASES_FILE = "ffn_biases.mem",
    parameter integer GELU_LUT_SHIFT = 4
) (
    input logic clk,
    input logic rst,
    input logic start,
    output logic start_ready,
    input logic signed [SIZE*WIDTH-1:0] input_vector,
    input logic signed [PROJ_OUT*WIDTH-1:0] residual_vector,
    input logic output_ready,
    output logic output_valid,
    output logic [((PROJ_OUT <= 2) ? 1 : $clog2(PROJ_OUT))-1:0] output_index,
    output logic signed [WIDTH-1:0] output_data,
    output logic done
);
    localparam integer INDEX_WIDTH = (SIZE <= 2) ? 1 : $clog2(SIZE);
    localparam integer PROJ_INDEX_WIDTH = (PROJ_OUT <= 2) ? 1 : $clog2(PROJ_OUT);
    localparam logic [1:0] IDLE = 2'd0, LAYERNORM = 2'd1, FFN = 2'd2;

    logic [1:0] state;
    logic signed [SIZE*WIDTH-1:0] normalized_vector;
    logic signed [PROJ_OUT*WIDTH-1:0] residual_latched;
    logic ln_start_ready, ln_output_valid, ln_done;
    logic [INDEX_WIDTH-1:0] ln_output_index;
    logic signed [WIDTH-1:0] ln_output_data;
    logic ffn_start_ready, ffn_output_valid, ffn_done;
    logic [PROJ_INDEX_WIDTH-1:0] ffn_output_index;
    logic signed [WIDTH-1:0] ffn_output_data;
    integer i;

    wire ln_start = (state == IDLE) && start && ln_start_ready;
    wire ffn_start = (state == LAYERNORM) && ln_done && ffn_start_ready;

    streaming_layernorm #(
        .WIDTH(WIDTH), .FRAC_BITS(FRAC_BITS), .SIZE(SIZE), .EPSILON_RAW(EPSILON_RAW),
        .WEIGHTS_FILE(LN_WEIGHTS_FILE), .BIASES_FILE(LN_BIASES_FILE)
    ) ln (
        .clk(clk), .rst(rst), .start(ln_start), .start_ready(ln_start_ready),
        .input_vector(input_vector), .output_ready(1'b1),
        .output_valid(ln_output_valid), .output_index(ln_output_index),
        .output_data(ln_output_data), .done(ln_done)
    );

    streaming_ffn #(
        .WIDTH(WIDTH), .FRAC_BITS(FRAC_BITS), .FC_IN(SIZE),
        .FC_OUT(FC_OUT), .PROJ_OUT(PROJ_OUT), .GELU_LUT_SHIFT(GELU_LUT_SHIFT),
        .FC_WEIGHTS_FILE(FFN_WEIGHTS_FILE), .FC_BIASES_FILE(FFN_BIASES_FILE)
    ) ffn (
        .clk(clk), .rst(rst), .start(ffn_start), .start_ready(ffn_start_ready),
        .input_vector(normalized_vector), .residual_vector(residual_latched),
        .output_ready(output_ready), .output_valid(ffn_output_valid),
        .output_index(ffn_output_index), .output_data(ffn_output_data),
        .done(ffn_done)
    );

    always_comb begin
        start_ready = (state == IDLE) && ln_start_ready && ffn_start_ready;
        output_valid = (state == FFN) && ffn_output_valid;
        output_index = ffn_output_index;
        output_data = ffn_output_data;
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            state <= IDLE;
            normalized_vector <= '0;
            residual_latched <= '0;
            done <= 1'b0;
        end else begin
            done <= 1'b0;
            if (state == IDLE && start && start_ready) begin
                residual_latched <= residual_vector;
                state <= LAYERNORM;
            end
            if (ln_output_valid)
                for (i = 0; i < SIZE; i = i + 1)
                    if (ln_output_index == i)
                        normalized_vector[i*WIDTH +: WIDTH] <= ln_output_data;
            if (state == LAYERNORM && ln_done && ffn_start_ready)
                state <= FFN;
            if (state == FFN && ffn_done) begin
                done <= 1'b1;
                state <= IDLE;
            end
        end
    end
endmodule
