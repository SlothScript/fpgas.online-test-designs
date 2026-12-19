// One complete decoder block: ln_1 over every prompt token, QKV projection,
// causal attention for every query position with the output projection and
// residual add, then ln_2, the MLP, and the final residual add for every
// token. Every stage reuses shared multipliers. Outputs are streamed as
// {token, lane} tagged values covering all prompt positions.
module streaming_decoder_block #(
    parameter integer WIDTH = 18,
    parameter integer FRAC_BITS = 12,
    parameter integer SEQUENCE_LENGTH = 13,
    parameter integer HIDDEN_SIZE = 64,
    parameter integer FC_OUT = 256,
    parameter integer HEADS = 16,
    parameter integer EXP_LUT_SHIFT = 4,
    parameter integer SCALE_Q = 1 << FRAC_BITS,
    parameter integer GELU_LUT_SHIFT = 4,
    parameter integer EPSILON_RAW = 1,
    parameter LN1_WEIGHTS_FILE = "ln_1_weights.mem",
    parameter LN1_BIASES_FILE = "ln_1_biases.mem",
    parameter LN2_WEIGHTS_FILE = "ln_2_weights.mem",
    parameter LN2_BIASES_FILE = "ln_2_biases.mem",
    parameter QKV_WEIGHTS_FILE = "weights.mem",
    parameter QKV_BIASES_FILE = "biases.mem",
    parameter PROJ_WEIGHTS_FILE = "outproj_weights.mem",
    parameter PROJ_BIASES_FILE = "outproj_biases.mem",
    parameter FFN_WEIGHTS_FILE = "ffn_weights.mem",
    parameter FFN_BIASES_FILE = "ffn_biases.mem",
    parameter integer TOKEN_INDEX_WIDTH = (SEQUENCE_LENGTH <= 2) ? 1 : $clog2(SEQUENCE_LENGTH),
    parameter integer INDEX_WIDTH = (HIDDEN_SIZE <= 2) ? 1 : $clog2(HIDDEN_SIZE),
    parameter integer OUTPUT_INDEX_WIDTH = TOKEN_INDEX_WIDTH + INDEX_WIDTH
) (
    input logic clk,
    input logic rst,
    input logic start,
    output logic start_ready,
    input logic signed [SEQUENCE_LENGTH*HIDDEN_SIZE*WIDTH-1:0] residual_vectors,
    input logic output_ready,
    output logic output_valid,
    output logic [OUTPUT_INDEX_WIDTH-1:0] output_index,
    output logic signed [WIDTH-1:0] output_data,
    output logic done
);
    localparam logic [2:0] IDLE = 3'd0, LN1 = 3'd1, ATTENTION_START = 3'd2,
                           ATTENTION = 3'd3, FFN_START = 3'd4, FFN = 3'd5;

    logic [2:0] state;
    logic [TOKEN_INDEX_WIDTH-1:0] token_index;
    logic [TOKEN_INDEX_WIDTH-1:0] ffn_token;
    logic signed [WIDTH-1:0] normalized_cache [0:SEQUENCE_LENGTH-1][0:HIDDEN_SIZE-1];
    logic signed [WIDTH-1:0] attention_outputs [0:SEQUENCE_LENGTH-1][0:HIDDEN_SIZE-1];
    logic signed [HIDDEN_SIZE*WIDTH-1:0] ln_input_vector;
    logic signed [SEQUENCE_LENGTH*HIDDEN_SIZE*WIDTH-1:0] attention_normalized;
    logic signed [HIDDEN_SIZE*WIDTH-1:0] attention_packed;
    logic ln_start, ln_start_ready, ln_output_valid, ln_done;
    logic [INDEX_WIDTH-1:0] ln_output_index;
    logic signed [WIDTH-1:0] ln_output_data;
    logic att_start, att_start_ready, att_output_valid, att_done;
    logic [OUTPUT_INDEX_WIDTH-1:0] att_output_index;
    logic signed [WIDTH-1:0] att_output_data;
    logic ffn_start, ffn_start_ready, ffn_output_valid, ffn_done;
    logic [INDEX_WIDTH-1:0] ffn_output_index;
    logic signed [WIDTH-1:0] ffn_output_data;
    integer i;

    wire [TOKEN_INDEX_WIDTH-1:0] att_token =
        att_output_index[OUTPUT_INDEX_WIDTH-1:INDEX_WIDTH];
    wire [INDEX_WIDTH-1:0] att_lane = att_output_index[INDEX_WIDTH-1:0];

    always_comb begin
        for (integer lane = 0; lane < HIDDEN_SIZE; lane = lane + 1)
            ln_input_vector[lane*WIDTH +: WIDTH] =
                residual_vectors[(token_index*HIDDEN_SIZE+lane)*WIDTH +: WIDTH];
        for (integer token = 0; token < SEQUENCE_LENGTH; token = token + 1)
            for (integer lane = 0; lane < HIDDEN_SIZE; lane = lane + 1)
                attention_normalized[(token*HIDDEN_SIZE+lane)*WIDTH +: WIDTH] =
                    normalized_cache[token][lane];
        for (integer lane = 0; lane < HIDDEN_SIZE; lane = lane + 1)
            attention_packed[lane*WIDTH +: WIDTH] = attention_outputs[ffn_token][lane];

        start_ready = (state == IDLE);
        // A start pulse is only safe while the child is idle and not reporting done.
        ln_start = (state == LN1) && ln_start_ready && !ln_done;
        att_start = (state == ATTENTION_START) && att_start_ready;
        ffn_start = (state == FFN_START) && ffn_start_ready;
        output_valid = (state == FFN) && ffn_output_valid;
        output_index = {ffn_token, ffn_output_index};
        output_data = ffn_output_data;
    end

    streaming_layernorm #(
        .WIDTH(WIDTH), .FRAC_BITS(FRAC_BITS), .SIZE(HIDDEN_SIZE),
        .EPSILON_RAW(EPSILON_RAW), .WEIGHTS_FILE(LN1_WEIGHTS_FILE),
        .BIASES_FILE(LN1_BIASES_FILE)
    ) ln_1 (
        .clk(clk), .rst(rst), .start(ln_start), .start_ready(ln_start_ready),
        .input_vector(ln_input_vector), .output_ready(1'b1),
        .output_valid(ln_output_valid), .output_index(ln_output_index),
        .output_data(ln_output_data), .done(ln_done)
    );

    streaming_attention #(
        .WIDTH(WIDTH), .FRAC_BITS(FRAC_BITS),
        .SEQUENCE_LENGTH(SEQUENCE_LENGTH), .HIDDEN_SIZE(HIDDEN_SIZE),
        .HEADS(HEADS), .EXP_LUT_SHIFT(EXP_LUT_SHIFT), .SCALE_Q(SCALE_Q),
        .QKV_WEIGHTS_FILE(QKV_WEIGHTS_FILE), .QKV_BIASES_FILE(QKV_BIASES_FILE),
        .PROJ_WEIGHTS_FILE(PROJ_WEIGHTS_FILE), .PROJ_BIASES_FILE(PROJ_BIASES_FILE)
    ) attention (
        .clk(clk), .rst(rst), .start(att_start), .start_ready(att_start_ready),
        .normalized_vectors(attention_normalized), .residual_vectors(residual_vectors),
        .output_ready(1'b1), .output_valid(att_output_valid),
        .output_index(att_output_index), .output_data(att_output_data),
        .done(att_done)
    );

    streaming_block_ffn #(
        .WIDTH(WIDTH), .FRAC_BITS(FRAC_BITS), .SIZE(HIDDEN_SIZE),
        .FC_OUT(FC_OUT), .PROJ_OUT(HIDDEN_SIZE), .EPSILON_RAW(EPSILON_RAW),
        .GELU_LUT_SHIFT(GELU_LUT_SHIFT),
        .LN_WEIGHTS_FILE(LN2_WEIGHTS_FILE), .LN_BIASES_FILE(LN2_BIASES_FILE),
        .FFN_WEIGHTS_FILE(FFN_WEIGHTS_FILE), .FFN_BIASES_FILE(FFN_BIASES_FILE)
    ) ffn_path (
        .clk(clk), .rst(rst), .start(ffn_start), .start_ready(ffn_start_ready),
        .input_vector(attention_packed), .residual_vector(attention_packed),
        .output_ready(output_ready), .output_valid(ffn_output_valid),
        .output_index(ffn_output_index), .output_data(ffn_output_data),
        .done(ffn_done)
    );

    always_ff @(posedge clk) begin
        if (rst) begin
            state <= IDLE;
            token_index <= '0;
            ffn_token <= '0;
            done <= 1'b0;
            for (i = 0; i < HIDDEN_SIZE; i = i + 1)
                for (integer token = 0; token < SEQUENCE_LENGTH; token = token + 1)
                    attention_outputs[token][i] <= '0;
        end else begin
            done <= 1'b0;
            case (state)
                IDLE: begin
                    if (start && start_ready) begin
                        token_index <= '0;
                        state <= LN1;
                    end
                end
                LN1: begin
                    if (ln_output_valid)
                        normalized_cache[token_index][ln_output_index] <= ln_output_data;
                    if (ln_done) begin
                        if (token_index == SEQUENCE_LENGTH - 1) state <= ATTENTION_START;
                        else token_index <= token_index + 1'b1;
                    end
                end
                ATTENTION_START: if (att_start) state <= ATTENTION;
                ATTENTION: begin
                    if (att_output_valid)
                        attention_outputs[att_token][att_lane] <= att_output_data;
                    if (att_done) begin
                        ffn_token <= '0;
                        state <= FFN_START;
                    end
                end
                FFN_START: if (ffn_start) state <= FFN;
                FFN: begin
                    if (ffn_done) begin
                        if (ffn_token == SEQUENCE_LENGTH - 1) begin
                            done <= 1'b1;
                            state <= IDLE;
                        end else begin
                            ffn_token <= ffn_token + 1'b1;
                            state <= FFN_START;
                        end
                    end
                end
                default: state <= IDLE;
            endcase
        end
    end
endmodule
