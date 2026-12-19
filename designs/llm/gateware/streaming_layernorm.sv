module streaming_layernorm #(
    parameter integer WIDTH = 18,
    parameter integer FRAC_BITS = 12,
    parameter integer SIZE = 64,
    parameter integer ACC_WIDTH = WIDTH * 4,
    parameter integer INDEX_WIDTH = (SIZE <= 2) ? 1 : $clog2(SIZE),
    parameter integer RSQRT_ENTRIES = 16 * (1 << FRAC_BITS) + 1,
    parameter integer RSQRT_INDEX_WIDTH = (RSQRT_ENTRIES <= 2) ? 1 : $clog2(RSQRT_ENTRIES),
    parameter integer EPSILON_RAW = 1,
    parameter WEIGHTS_FILE = "ln_weights.mem",
    parameter BIASES_FILE = "ln_biases.mem"
) (
    input logic clk,
    input logic rst,
    input logic start,
    output logic start_ready,
    input logic signed [SIZE*WIDTH-1:0] input_vector,
    input logic output_ready,
    output logic output_valid,
    output logic [INDEX_WIDTH-1:0] output_index,
    output logic signed [WIDTH-1:0] output_data,
    output logic done
);
    localparam logic [2:0] IDLE = 3'd0;
    localparam logic [2:0] SUM = 3'd1;
    localparam logic [2:0] VARIANCE = 3'd2;
    localparam logic [2:0] NORM_RSQRT = 3'd3;
    localparam logic [2:0] NORM_SCALE = 3'd4;
    localparam logic [2:0] SCALE_BIAS = 3'd5,
                           OUTPUT = 3'd6;

    logic [2:0] state;
    logic signed [WIDTH-1:0] input_latched [0:SIZE-1];
    logic signed [WIDTH-1:0] weights [0:SIZE-1];
    logic signed [WIDTH-1:0] biases [0:SIZE-1];
    logic signed [WIDTH-1:0] rsqrt_table [0:RSQRT_ENTRIES-1];
    logic signed [WIDTH:0] centered [0:SIZE-1];
    logic signed [WIDTH-1:0] normalized [0:SIZE-1];
    logic signed [ACC_WIDTH-1:0] sum_accumulator;
    logic signed [ACC_WIDTH-1:0] variance_accumulator;
    logic signed [WIDTH-1:0] inverse_std;
    logic signed [ACC_WIDTH-1:0] variance_raw;
    logic [INDEX_WIDTH-1:0] index;
    integer init_index;

    wire signed [WIDTH-1:0] input_value = input_latched[index];
    wire signed [WIDTH:0] center_value = $signed(input_value) - $signed(sum_accumulator / SIZE);
    wire signed [WIDTH:0] mac_a = (state == VARIANCE) ? center_value :
                                  (state == NORM_SCALE) ? centered[index] :
                                  normalized[index];
    wire signed [WIDTH:0] mac_b = (state == VARIANCE) ? center_value :
                                  (state == NORM_SCALE) ? inverse_std :
                                  weights[index];
    wire signed [2*(WIDTH+1)-1:0] mac_product = $signed(mac_a) * $signed(mac_b);
    wire signed [ACC_WIDTH-1:0] mac_q = $signed(mac_product) >>> FRAC_BITS;
    wire signed [WIDTH-1:0] rsqrt_value = rsqrt_table[
        (variance_raw < 0) ? 0 :
        (variance_raw >= RSQRT_ENTRIES) ? RSQRT_ENTRIES-1 : variance_raw[RSQRT_INDEX_WIDTH-1:0]];
    wire signed [WIDTH-1:0] norm_value = mac_q;
    wire signed [WIDTH-1:0] scaled_value = mac_q + $signed(biases[index]);

    initial begin
        $readmemh(WEIGHTS_FILE, weights);
        $readmemh(BIASES_FILE, biases);
        $readmemh("rsqrt.mem", rsqrt_table);
    end

    always_comb start_ready = (state == IDLE);

    always_ff @(posedge clk) begin
        if (rst) begin
            state <= IDLE;
            index <= '0;
            sum_accumulator <= '0;
            variance_accumulator <= '0;
            inverse_std <= '0;
            variance_raw <= '0;
            output_valid <= 1'b0;
            output_index <= '0;
            output_data <= '0;
            done <= 1'b0;
            for (init_index = 0; init_index < SIZE; init_index = init_index + 1) begin
                centered[init_index] <= '0;
                normalized[init_index] <= '0;
            end
        end else begin
            done <= 1'b0;
            case (state)
                IDLE: begin
                    output_valid <= 1'b0;
                    if (start) begin
                        for (init_index = 0; init_index < SIZE; init_index = init_index + 1)
                            input_latched[init_index] <=
                                $signed(input_vector[init_index*WIDTH +: WIDTH]);
                        index <= '0;
                        sum_accumulator <= '0;
                        state <= SUM;
                    end
                end
                SUM: begin
                    sum_accumulator <= sum_accumulator + input_latched[index];
                    if (index == SIZE - 1) begin
                        index <= '0;
                        variance_accumulator <= '0;
                        state <= VARIANCE;
                    end else index <= index + 1'b1;
                end
                VARIANCE: begin
                    centered[index] <= center_value;
                    variance_accumulator <= variance_accumulator + mac_q;
                    if (index == SIZE - 1) begin
                        variance_raw <= (variance_accumulator + mac_q) / SIZE + EPSILON_RAW;
                        state <= NORM_RSQRT;
                    end else index <= index + 1'b1;
                end
                NORM_RSQRT: begin
                    inverse_std <= rsqrt_value;
                    index <= '0;
                    state <= NORM_SCALE;
                end
                NORM_SCALE: begin
                    normalized[index] <= norm_value;
                    if (index == SIZE - 1) begin
                        index <= '0;
                        state <= SCALE_BIAS;
                    end else index <= index + 1'b1;
                end
                SCALE_BIAS: begin
                    normalized[index] <= scaled_value;
                    if (index == SIZE - 1) begin
                        index <= '0;
                        state <= OUTPUT;
                    end else index <= index + 1'b1;
                end
                OUTPUT: begin
                    if (!output_valid) begin
                        output_data <= normalized[index];
                        output_index <= index;
                        output_valid <= 1'b1;
                    end else if (output_ready) begin
                        if (index == SIZE - 1) begin
                            output_valid <= 1'b0;
                            done <= 1'b1;
                            state <= IDLE;
                        end else begin
                            index <= index + 1'b1;
                            output_data <= normalized[index + 1'b1];
                            output_index <= index + 1'b1;
                        end
                    end
                end
                default: state <= IDLE;
            endcase
        end
    end
endmodule
