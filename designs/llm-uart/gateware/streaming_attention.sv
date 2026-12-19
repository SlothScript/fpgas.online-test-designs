// Prompt-wide streaming attention. The Q/K/V projections for every prompt
// token run through one shared matvec multiplier, then the causal attention
// core runs once per query position (0..SEQUENCE_LENGTH-1) with shared
// multipliers and one softmax divider, followed each time by the attention
// output projection through a second shared matvec and the residual add for
// that token. Outputs are streamed as {token, lane} tagged values covering
// every prompt position. Only the pre-ln_1 hidden states and the per-token
// residuals are inputs.
module streaming_attention #(
    parameter integer WIDTH = 18,
    parameter integer FRAC_BITS = 12,
    parameter integer SEQUENCE_LENGTH = 13,
    parameter integer HIDDEN_SIZE = 64,
    parameter integer HEADS = 16,
    parameter integer EXP_LUT_SHIFT = 4,
    parameter integer SCALE_Q = 1 << FRAC_BITS,
    parameter QKV_WEIGHTS_FILE = "weights.mem",
    parameter QKV_BIASES_FILE = "biases.mem",
    parameter PROJ_WEIGHTS_FILE = "outproj_weights.mem",
    parameter PROJ_BIASES_FILE = "outproj_biases.mem",
    parameter integer QKV_SIZE = HIDDEN_SIZE * 3,
    parameter integer TOKEN_INDEX_WIDTH = (SEQUENCE_LENGTH <= 2) ? 1 : $clog2(SEQUENCE_LENGTH),
    parameter integer QKV_INDEX_WIDTH = (QKV_SIZE <= 2) ? 1 : $clog2(QKV_SIZE),
    parameter integer INDEX_WIDTH = (HIDDEN_SIZE <= 2) ? 1 : $clog2(HIDDEN_SIZE),
    parameter integer OUTPUT_INDEX_WIDTH = TOKEN_INDEX_WIDTH + INDEX_WIDTH
) (
    input logic clk,
    input logic rst,
    input logic start,
    output logic start_ready,
    input logic signed [SEQUENCE_LENGTH*HIDDEN_SIZE*WIDTH-1:0] normalized_vectors,
    input logic signed [SEQUENCE_LENGTH*HIDDEN_SIZE*WIDTH-1:0] residual_vectors,
    input logic output_ready,
    output logic output_valid,
    output logic [OUTPUT_INDEX_WIDTH-1:0] output_index,
    output logic signed [WIDTH-1:0] output_data,
    output logic done
);
    localparam integer HEAD_DIM = HIDDEN_SIZE / HEADS;
    localparam logic [3:0] IDLE = 4'd0, FEED = 4'd1, COLLECT = 4'd2,
                           NEXT_TOKEN = 4'd3, ATTENTION_START = 4'd4,
                           ATTENTION = 4'd5, PROJ_START = 4'd6, PROJ = 4'd7,
                           OUTPUT = 4'd8;

    logic [3:0] state;
    logic [TOKEN_INDEX_WIDTH-1:0] token_index;
    logic [TOKEN_INDEX_WIDTH-1:0] query_cursor;
    logic [INDEX_WIDTH-1:0] output_cursor;
    logic signed [WIDTH-1:0] normalized_cache [0:SEQUENCE_LENGTH-1][0:HIDDEN_SIZE-1];
    logic signed [WIDTH-1:0] qkv_cache [0:SEQUENCE_LENGTH-1][0:QKV_SIZE-1];
    logic signed [WIDTH-1:0] attended_buffer [0:HIDDEN_SIZE-1];
    logic signed [WIDTH-1:0] projected_buffer [0:HIDDEN_SIZE-1];
    logic signed [HIDDEN_SIZE*WIDTH-1:0] mac_input_vector;
    logic signed [HIDDEN_SIZE*WIDTH-1:0] attended_packed;
    logic signed [HIDDEN_SIZE*WIDTH-1:0] core_query;
    logic signed [SEQUENCE_LENGTH*HIDDEN_SIZE*WIDTH-1:0] core_keys;
    logic signed [SEQUENCE_LENGTH*HIDDEN_SIZE*WIDTH-1:0] core_values;
    logic mac_start, mac_start_ready, mac_output_valid, mac_done;
    logic [QKV_INDEX_WIDTH-1:0] mac_output_index;
    logic signed [WIDTH-1:0] mac_output_data;
    logic core_start, core_start_ready, core_output_valid, core_done;
    logic [INDEX_WIDTH-1:0] core_output_index;
    logic signed [WIDTH-1:0] core_output_data;
    logic proj_start, proj_start_ready, proj_output_valid, proj_done;
    logic [INDEX_WIDTH-1:0] proj_output_index;
    logic signed [WIDTH-1:0] proj_output_data;
    integer i;

    always_comb begin
        mac_input_vector = '0;
        for (integer lane = 0; lane < HIDDEN_SIZE; lane = lane + 1)
            mac_input_vector[lane*WIDTH +: WIDTH] =
                normalized_cache[token_index][lane];
        core_query = '0;
        for (integer lane = 0; lane < HIDDEN_SIZE; lane = lane + 1)
            core_query[lane*WIDTH +: WIDTH] = qkv_cache[query_cursor][lane];
        core_keys = '0;
        core_values = '0;
        for (integer token = 0; token < SEQUENCE_LENGTH; token = token + 1)
            for (integer lane = 0; lane < HIDDEN_SIZE; lane = lane + 1) begin
                core_keys[(token*HIDDEN_SIZE+lane)*WIDTH +: WIDTH] =
                    qkv_cache[token][HIDDEN_SIZE + lane];
                core_values[(token*HIDDEN_SIZE+lane)*WIDTH +: WIDTH] =
                    qkv_cache[token][2*HIDDEN_SIZE + lane];
            end
        attended_packed = '0;
        for (integer lane = 0; lane < HIDDEN_SIZE; lane = lane + 1)
            attended_packed[lane*WIDTH +: WIDTH] = attended_buffer[lane];
        start_ready = (state == IDLE) && mac_start_ready;
        mac_start = (state == FEED) && mac_start_ready;
        core_start = (state == ATTENTION_START) && core_start_ready;
        proj_start = (state == PROJ_START) && proj_start_ready;
    end

    streaming_matvec #(
        .WIDTH(WIDTH), .FRAC_BITS(FRAC_BITS),
        .IN_SIZE(HIDDEN_SIZE), .OUT_SIZE(QKV_SIZE),
        .WEIGHTS_FILE(QKV_WEIGHTS_FILE), .BIASES_FILE(QKV_BIASES_FILE)
    ) qkv_engine (
        .clk(clk), .rst(rst), .start(mac_start), .start_ready(mac_start_ready),
        .input_vector(mac_input_vector), .output_ready(1'b1),
        .output_valid(mac_output_valid), .output_index(mac_output_index),
        .output_data(mac_output_data), .done(mac_done)
    );

    streaming_attn_core #(
        .WIDTH(WIDTH), .FRAC_BITS(FRAC_BITS), .HEADS(HEADS),
        .HEAD_DIM(HEAD_DIM), .SEQUENCE_LENGTH(SEQUENCE_LENGTH),
        .EXP_LUT_SHIFT(EXP_LUT_SHIFT), .SCALE_Q(SCALE_Q)
    ) attn_core (
        .clk(clk), .rst(rst), .start(core_start), .start_ready(core_start_ready),
        .query_position(query_cursor),
        .query_vector(core_query), .keys_vector(core_keys),
        .values_vector(core_values), .output_ready(1'b1),
        .output_valid(core_output_valid), .output_index(core_output_index),
        .output_data(core_output_data), .done(core_done)
    );

    streaming_matvec #(
        .WIDTH(WIDTH), .FRAC_BITS(FRAC_BITS),
        .IN_SIZE(HIDDEN_SIZE), .OUT_SIZE(HIDDEN_SIZE),
        .WEIGHTS_FILE(PROJ_WEIGHTS_FILE), .BIASES_FILE(PROJ_BIASES_FILE)
    ) out_projection (
        .clk(clk), .rst(rst), .start(proj_start), .start_ready(proj_start_ready),
        .input_vector(attended_packed), .output_ready(1'b1),
        .output_valid(proj_output_valid), .output_index(proj_output_index),
        .output_data(proj_output_data), .done(proj_done)
    );

    always_ff @(posedge clk) begin
        if (rst) begin
            state <= IDLE;
            token_index <= '0;
            query_cursor <= '0;
            output_cursor <= '0;
            output_valid <= 1'b0;
            output_index <= '0;
            output_data <= '0;
            done <= 1'b0;
            for (i = 0; i < SEQUENCE_LENGTH; i = i + 1)
                for (integer lane = 0; lane < HIDDEN_SIZE; lane = lane + 1)
                    normalized_cache[i][lane] <= '0;
            for (i = 0; i < HIDDEN_SIZE; i = i + 1) begin
                attended_buffer[i] <= '0;
                projected_buffer[i] <= '0;
            end
        end else begin
            done <= 1'b0;
            case (state)
                IDLE: begin
                    output_valid <= 1'b0;
                    if (start && start_ready) begin
                        for (i = 0; i < SEQUENCE_LENGTH; i = i + 1)
                            for (integer lane = 0; lane < HIDDEN_SIZE; lane = lane + 1)
                                normalized_cache[i][lane] <=
                                    $signed(normalized_vectors[(i*HIDDEN_SIZE+lane)*WIDTH +: WIDTH]);
                        token_index <= '0;
                        query_cursor <= '0;
                        state <= FEED;
                    end
                end
                FEED: if (mac_start_ready) state <= COLLECT;
                COLLECT: begin
                    if (mac_output_valid)
                        qkv_cache[token_index][mac_output_index] <= mac_output_data;
                    if (mac_done) state <= NEXT_TOKEN;
                end
                NEXT_TOKEN: begin
                    if (token_index == SEQUENCE_LENGTH - 1) begin
                        output_cursor <= '0;
                        state <= ATTENTION_START;
                    end else begin
                        token_index <= token_index + 1'b1;
                        state <= FEED;
                    end
                end
                ATTENTION_START: if (core_start) state <= ATTENTION;
                ATTENTION: begin
                    if (core_output_valid)
                        attended_buffer[core_output_index] <= core_output_data;
                    if (core_done) state <= PROJ_START;
                end
                PROJ_START: if (proj_start) state <= PROJ;
                PROJ: begin
                    if (proj_output_valid)
                        projected_buffer[proj_output_index] <= proj_output_data;
                    if (proj_done) begin
                        output_cursor <= '0;
                        state <= OUTPUT;
                    end
                end
                OUTPUT: begin
                    if (!output_valid) begin
                        output_data <= projected_buffer[output_cursor] +
                            $signed(residual_vectors[
                                (query_cursor*HIDDEN_SIZE + output_cursor)*WIDTH +: WIDTH]);
                        output_index <= {query_cursor, output_cursor};
                        output_valid <= 1'b1;
                    end else if (output_ready) begin
                        if (output_cursor == HIDDEN_SIZE - 1) begin
                            output_valid <= 1'b0;
                            if (query_cursor == SEQUENCE_LENGTH - 1) begin
                                done <= 1'b1;
                                state <= IDLE;
                            end else begin
                                query_cursor <= query_cursor + 1'b1;
                                state <= ATTENTION_START;
                            end
                        end else begin
                            output_cursor <= output_cursor + 1'b1;
                            output_data <= projected_buffer[output_cursor + 1'b1] +
                                $signed(residual_vectors[
                                    (query_cursor*HIDDEN_SIZE + output_cursor + 1'b1)*WIDTH +: WIDTH]);
                            output_index <= {query_cursor, output_cursor + 1'b1};
                        end
                    end
                end
                default: state <= IDLE;
            endcase
        end
    end
endmodule
