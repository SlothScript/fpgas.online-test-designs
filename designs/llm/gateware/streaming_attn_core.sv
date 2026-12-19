// Sequential causal attention core. One shared multiplier computes every Q.K
// score, one applies the attention scale, one accumulates the weighted value
// sum, and one shared divider produces the softmax probabilities, so the whole
// attention operation costs a handful of multipliers instead of one per term.
// The arithmetic mirrors the GraphIR interpreter's attention op bit for bit:
// floor-shifted dot products, a clamped exponential table lookup over
// score-minus-max, truncating division, and per-term shifts before the sum.
module streaming_attn_core #(
    parameter integer WIDTH = 18,
    parameter integer FRAC_BITS = 12,
    parameter integer HEADS = 16,
    parameter integer HEAD_DIM = 4,
    parameter integer SEQUENCE_LENGTH = 13,
    parameter integer EXP_LUT_SHIFT = 4,
    parameter integer SCALE_Q = 1 << FRAC_BITS,
    parameter integer ACC_WIDTH = WIDTH * 4,
    parameter EXP_FILE = "attn_exp.mem",
    parameter integer TOKEN_INDEX_WIDTH = (SEQUENCE_LENGTH <= 2) ? 1 : $clog2(SEQUENCE_LENGTH),
    parameter integer HEAD_INDEX_WIDTH = (HEADS <= 2) ? 1 : $clog2(HEADS),
    parameter integer DIM_INDEX_WIDTH = (HEAD_DIM <= 2) ? 1 : $clog2(HEAD_DIM),
    parameter integer OUT_INDEX_WIDTH = (HEADS*HEAD_DIM <= 2) ? 1 : $clog2(HEADS*HEAD_DIM)
) (
    input logic clk,
    input logic rst,
    input logic start,
    output logic start_ready,
    input logic [TOKEN_INDEX_WIDTH-1:0] query_position,
    input logic signed [HEADS*HEAD_DIM*WIDTH-1:0] query_vector,
    input logic signed [SEQUENCE_LENGTH*HEADS*HEAD_DIM*WIDTH-1:0] keys_vector,
    input logic signed [SEQUENCE_LENGTH*HEADS*HEAD_DIM*WIDTH-1:0] values_vector,
    input logic output_ready,
    output logic output_valid,
    output logic [OUT_INDEX_WIDTH-1:0] output_index,
    output logic signed [WIDTH-1:0] output_data,
    output logic done
);
    localparam integer QUERY_SIZE = HEADS * HEAD_DIM;
    localparam integer KV_SIZE = SEQUENCE_LENGTH * QUERY_SIZE;
    localparam integer EXP_SHIFT = (FRAC_BITS > EXP_LUT_SHIFT) ? FRAC_BITS - EXP_LUT_SHIFT : 0;
    localparam integer EXP_OFFSET = -(8 << FRAC_BITS);
    localparam integer EXP_ENTRIES = ((8 << FRAC_BITS) >> EXP_SHIFT) + 1;
    localparam integer EXP_LIMIT = EXP_OFFSET + ((EXP_ENTRIES - 1) << EXP_SHIFT);
    localparam signed [ACC_WIDTH-1:0] MIN_SCORE = {1'b1, {(ACC_WIDTH-1){1'b0}}};
    localparam logic [3:0] IDLE = 4'd0, DOT = 4'd1, SCORE = 4'd2, EXP = 4'd3,
                           DIVIDE = 4'd4, ACCUM = 4'd5, OUTPUT = 4'd6;

    logic [3:0] state;
    logic [TOKEN_INDEX_WIDTH-1:0] token_index;
    logic [DIM_INDEX_WIDTH-1:0] dim_index;
    logic [HEAD_INDEX_WIDTH-1:0] head_index;
    logic [OUT_INDEX_WIDTH-1:0] output_cursor;
    logic signed [ACC_WIDTH-1:0] dot_acc;
    logic signed [ACC_WIDTH-1:0] max_score;
    logic signed [ACC_WIDTH-1:0] denominator;
    logic signed [ACC_WIDTH-1:0] result_acc;
    logic signed [ACC_WIDTH-1:0] scores [0:SEQUENCE_LENGTH-1];
    logic signed [WIDTH-1:0] exp_values [0:SEQUENCE_LENGTH-1];
    logic signed [WIDTH-1:0] probabilities [0:SEQUENCE_LENGTH-1];
    logic signed [WIDTH-1:0] result_buffer [0:QUERY_SIZE-1];
    logic signed [WIDTH-1:0] exp_table [0:EXP_ENTRIES-1];
    integer copy_index;

    initial begin
        $readmemh(EXP_FILE, exp_table);
    end

    function automatic signed [WIDTH-1:0] exp_lookup(input logic signed [ACC_WIDTH-1:0] value);
        integer lut_index;
        begin
            if (value < EXP_OFFSET) exp_lookup = exp_table[0];
            else if (value > EXP_LIMIT) exp_lookup = exp_table[EXP_ENTRIES-1];
            else begin
                lut_index = (value - EXP_OFFSET) >>> EXP_SHIFT;
                exp_lookup = exp_table[lut_index];
            end
        end
    endfunction

    wire signed [WIDTH-1:0] query_lane =
        query_vector[(head_index*HEAD_DIM + dim_index)*WIDTH +: WIDTH];
    wire signed [WIDTH-1:0] key_lane =
        keys_vector[((token_index*HEADS + head_index)*HEAD_DIM + dim_index)*WIDTH +: WIDTH];
    wire signed [WIDTH-1:0] value_lane =
        values_vector[((token_index*HEADS + head_index)*HEAD_DIM + dim_index)*WIDTH +: WIDTH];
    wire signed [2*WIDTH-1:0] dot_product = $signed(query_lane) * $signed(key_lane);
    wire signed [ACC_WIDTH-1:0] shifted_dot = dot_acc >>> FRAC_BITS;
    wire signed [2*ACC_WIDTH-1:0] scaled_dot = shifted_dot * SCALE_Q;
    wire signed [ACC_WIDTH-1:0] score_value = scaled_dot >>> FRAC_BITS;
    wire signed [ACC_WIDTH-1:0] score_difference = scores[token_index] - max_score;
    wire signed [WIDTH-1:0] exp_current = exp_lookup(score_difference);
    wire signed [ACC_WIDTH-1:0] exp_numerator = exp_values[token_index] <<< FRAC_BITS;
    wire signed [2*WIDTH-1:0] value_product =
        $signed(probabilities[token_index]) * $signed(value_lane);
    wire signed [ACC_WIDTH-1:0] value_term = value_product >>> FRAC_BITS;
    wire signed [ACC_WIDTH-1:0] result_total = result_acc + value_term;

    always_comb begin
        start_ready = (state == IDLE);
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            state <= IDLE;
            token_index <= '0;
            dim_index <= '0;
            head_index <= '0;
            output_cursor <= '0;
            dot_acc <= '0;
            max_score <= '0;
            denominator <= '0;
            result_acc <= '0;
            output_valid <= 1'b0;
            output_index <= '0;
            output_data <= '0;
            done <= 1'b0;
        end else begin
            done <= 1'b0;
            case (state)
                IDLE: begin
                    output_valid <= 1'b0;
                    if (start) begin
                        token_index <= '0;
                        dim_index <= '0;
                        head_index <= '0;
                        dot_acc <= '0;
                        max_score <= MIN_SCORE;
                        denominator <= '0;
                        result_acc <= '0;
                        state <= DOT;
                    end
                end
                DOT: begin
                    dot_acc <= dot_acc + dot_product;
                    if (dim_index == HEAD_DIM - 1) state <= SCORE;
                    else dim_index <= dim_index + 1'b1;
                end
                SCORE: begin
                    scores[token_index] <= score_value;
                    if (score_value > max_score) max_score <= score_value;
                    dot_acc <= '0;
                    dim_index <= '0;
                    if (token_index == query_position) begin
                        token_index <= '0;
                        state <= EXP;
                    end else begin
                        token_index <= token_index + 1'b1;
                        state <= DOT;
                    end
                end
                EXP: begin
                    exp_values[token_index] <= exp_current;
                    denominator <= denominator + exp_current;
                    if (token_index == query_position) begin
                        token_index <= '0;
                        state <= DIVIDE;
                    end else begin
                        token_index <= token_index + 1'b1;
                    end
                end
                DIVIDE: begin
                    probabilities[token_index] <= exp_numerator / denominator;
                    if (token_index == query_position) begin
                        token_index <= '0;
                        dim_index <= '0;
                        result_acc <= '0;
                        state <= ACCUM;
                    end else begin
                        token_index <= token_index + 1'b1;
                    end
                end
                ACCUM: begin
                    if (token_index == query_position) begin
                        result_buffer[head_index*HEAD_DIM + dim_index] <= result_total;
                        result_acc <= '0;
                        token_index <= '0;
                        if (dim_index == HEAD_DIM - 1) begin
                            dim_index <= '0;
                            if (head_index == HEADS - 1) begin
                                output_cursor <= '0;
                                state <= OUTPUT;
                            end else begin
                                head_index <= head_index + 1'b1;
                                dot_acc <= '0;
                                max_score <= MIN_SCORE;
                                denominator <= '0;
                                state <= DOT;
                            end
                        end else begin
                            dim_index <= dim_index + 1'b1;
                        end
                    end else begin
                        result_acc <= result_total;
                        token_index <= token_index + 1'b1;
                    end
                end
                OUTPUT: begin
                    if (!output_valid) begin
                        output_data <= result_buffer[output_cursor];
                        output_index <= output_cursor;
                        output_valid <= 1'b1;
                    end else if (output_ready) begin
                        if (output_cursor == QUERY_SIZE - 1) begin
                            output_valid <= 1'b0;
                            done <= 1'b1;
                            state <= IDLE;
                        end else begin
                            output_cursor <= output_cursor + 1'b1;
                            output_data <= result_buffer[output_cursor + 1'b1];
                            output_index <= output_cursor + 1'b1;
                        end
                    end
                end
                default: state <= IDLE;
            endcase
        end
    end
endmodule
