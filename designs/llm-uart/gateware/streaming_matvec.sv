module streaming_matvec #(
    parameter integer WIDTH = 18,
    parameter integer FRAC_BITS = 12,
    parameter integer IN_SIZE = 64,
    parameter integer OUT_SIZE = 256,
    parameter integer ACC_WIDTH = WIDTH * 4,
    parameter integer IN_INDEX_WIDTH = (IN_SIZE <= 2) ? 1 : $clog2(IN_SIZE),
    parameter integer OUT_INDEX_WIDTH = (OUT_SIZE <= 2) ? 1 : $clog2(OUT_SIZE),
    parameter integer WEIGHT_INDEX_WIDTH = (IN_SIZE*OUT_SIZE <= 2) ? 1 : $clog2(IN_SIZE*OUT_SIZE),
    parameter WEIGHTS_FILE = "weights.mem",
    parameter BIASES_FILE = "biases.mem"
) (
    input  logic clk,
    input  logic rst,
    input  logic start,
    output logic start_ready,
    input  logic signed [IN_SIZE*WIDTH-1:0] input_vector,
    input  logic output_ready,
    output logic output_valid,
    output logic [OUT_INDEX_WIDTH-1:0] output_index,
    output logic signed [WIDTH-1:0] output_data,
    output logic done
);
    localparam logic [1:0] IDLE = 2'd0;
    localparam logic [1:0] COMPUTE = 2'd1;
    localparam logic [1:0] WAIT_OUTPUT = 2'd2;

    logic [1:0] state;
    logic signed [WIDTH-1:0] input_latched [0:IN_SIZE-1];
    logic [IN_INDEX_WIDTH-1:0] input_index;
    logic [OUT_INDEX_WIDTH-1:0] row_index;
    logic [WEIGHT_INDEX_WIDTH-1:0] weight_index;
    logic signed [ACC_WIDTH-1:0] accumulator;
    logic signed [WIDTH-1:0] weights [0:IN_SIZE*OUT_SIZE-1];
    logic signed [WIDTH-1:0] biases [0:OUT_SIZE-1];
    integer input_copy_index;

    wire signed [WIDTH-1:0] activation =
        $signed(input_latched[input_index]);
    wire signed [WIDTH-1:0] weight =
        weights[weight_index];
    wire signed [2*WIDTH-1:0] product = $signed(activation) * $signed(weight);
    wire signed [ACC_WIDTH-1:0] accumulated = accumulator + $signed(product);

    initial begin
        $readmemh(WEIGHTS_FILE, weights);
        $readmemh(BIASES_FILE, biases);
    end

    always_comb begin
        start_ready = (state == IDLE);
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            state <= IDLE;
            for (input_copy_index = 0; input_copy_index < IN_SIZE; input_copy_index = input_copy_index + 1)
                input_latched[input_copy_index] <= '0;
            input_index <= '0;
            row_index <= '0;
            weight_index <= '0;
            accumulator <= '0;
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
                        for (input_copy_index = 0; input_copy_index < IN_SIZE; input_copy_index = input_copy_index + 1)
                            input_latched[input_copy_index] <=
                                $signed(input_vector[input_copy_index*WIDTH +: WIDTH]);
                        input_index <= '0;
                        row_index <= '0;
                        weight_index <= '0;
                        accumulator <= $signed(biases[0]) <<< FRAC_BITS;
                        state <= COMPUTE;
                    end
                end
                COMPUTE: begin
                    weight_index <= weight_index + 1'b1;
                    if (input_index == IN_SIZE - 1) begin
                        output_data <= $signed(accumulated) >>> FRAC_BITS;
                        output_index <= row_index;
                        output_valid <= 1'b1;
                        state <= WAIT_OUTPUT;
                    end else begin
                        accumulator <= accumulated;
                        input_index <= input_index + 1'b1;
                    end
                end
                WAIT_OUTPUT: begin
                    if (output_valid && output_ready) begin
                        output_valid <= 1'b0;
                        if (row_index == OUT_SIZE - 1) begin
                            done <= 1'b1;
                            state <= IDLE;
                        end else begin
                            row_index <= row_index + 1'b1;
                            input_index <= '0;
                            accumulator <= $signed(biases[row_index + 1'b1]) <<< FRAC_BITS;
                            state <= COMPUTE;
                        end
                    end
                end
                default: state <= IDLE;
            endcase
        end
    end
endmodule
