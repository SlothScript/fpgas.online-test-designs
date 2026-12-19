module streaming_ffn #(
    parameter integer WIDTH = 18,
    parameter integer FRAC_BITS = 12,
    parameter integer FC_IN = 64,
    parameter integer FC_OUT = 256,
    parameter integer PROJ_OUT = 64,
    parameter integer ACC_WIDTH = WIDTH * 4,
    parameter integer MAX_INPUT_SIZE = (FC_IN > FC_OUT) ? FC_IN : FC_OUT,
    parameter integer INPUT_INDEX_WIDTH = (MAX_INPUT_SIZE <= 2) ? 1 : $clog2(MAX_INPUT_SIZE),
    parameter integer FC_ROW_INDEX_WIDTH = (FC_OUT <= 2) ? 1 : $clog2(FC_OUT),
    parameter integer PROJ_ROW_INDEX_WIDTH = (PROJ_OUT <= 2) ? 1 : $clog2(PROJ_OUT),
    parameter integer WEIGHT_INDEX_WIDTH =
        (FC_IN*FC_OUT + FC_OUT*PROJ_OUT <= 2) ? 1 :
        $clog2(FC_IN*FC_OUT + FC_OUT*PROJ_OUT),
    parameter integer ACTIVATION_INDEX_WIDTH = (FC_OUT <= 2) ? 1 : $clog2(FC_OUT),
    // GELU table step is 2**-GELU_LUT_SHIFT real units; the full model needs
    // a finer table (8) than the standalone block path (4).
    parameter integer GELU_LUT_SHIFT = 4,
    parameter FC_WEIGHTS_FILE = "ffn_weights.mem",
    parameter FC_BIASES_FILE = "ffn_biases.mem"
) (
    input  logic clk,
    input  logic rst,
    input  logic start,
    output logic start_ready,
    input  logic signed [FC_IN*WIDTH-1:0] input_vector,
    input  logic signed [PROJ_OUT*WIDTH-1:0] residual_vector,
    input  logic output_ready,
    output logic output_valid,
    output logic [PROJ_ROW_INDEX_WIDTH-1:0] output_index,
    output logic signed [WIDTH-1:0] output_data,
    output logic done
);
    localparam integer FC_WEIGHT_COUNT = FC_IN * FC_OUT;
    localparam integer PROJ_WEIGHT_COUNT = FC_OUT * PROJ_OUT;
    localparam integer TOTAL_WEIGHT_COUNT = FC_WEIGHT_COUNT + PROJ_WEIGHT_COUNT;
    localparam integer GELU_OFFSET = -(8 * (1 << FRAC_BITS));
    localparam integer GELU_SHIFT =
        (FRAC_BITS > GELU_LUT_SHIFT) ? FRAC_BITS - GELU_LUT_SHIFT : 0;
    localparam integer GELU_STEP = 1 << GELU_SHIFT;
    localparam integer GELU_ENTRIES = 16 * (1 << FRAC_BITS) / GELU_STEP + 1;
    localparam logic [2:0] IDLE = 3'd0;
    localparam logic [2:0] FC_COMPUTE = 3'd1;
    localparam logic [2:0] ACTIVATE = 3'd2;
    localparam logic [2:0] PROJ_COMPUTE = 3'd3;
    localparam logic [2:0] WAIT_OUTPUT = 3'd4;

    logic [2:0] state;
    logic signed [WIDTH-1:0] input_latched [0:FC_IN-1];
    logic signed [WIDTH-1:0] residual_latched [0:PROJ_OUT-1];
    logic signed [WIDTH-1:0] hidden_buffer [0:FC_OUT-1];
    logic signed [WIDTH-1:0] weights [0:TOTAL_WEIGHT_COUNT-1];
    logic signed [WIDTH-1:0] biases [0:FC_OUT+PROJ_OUT-1];
    logic signed [WIDTH-1:0] gelu_table [0:GELU_ENTRIES-1];
    logic [INPUT_INDEX_WIDTH-1:0] input_index;
    logic [FC_ROW_INDEX_WIDTH-1:0] fc_row_index;
    logic [PROJ_ROW_INDEX_WIDTH-1:0] proj_row_index;
    logic [ACTIVATION_INDEX_WIDTH-1:0] activation_index;
    logic [WEIGHT_INDEX_WIDTH-1:0] weight_index;
    logic signed [ACC_WIDTH-1:0] accumulator;
    integer copy_index;

    wire signed [WIDTH-1:0] activation =
        (state == FC_COMPUTE) ? input_latched[input_index] : hidden_buffer[input_index];
    wire signed [WIDTH-1:0] weight = weights[weight_index];
    wire signed [2*WIDTH-1:0] product = $signed(activation) * $signed(weight);
    wire signed [ACC_WIDTH-1:0] accumulated = accumulator + $signed(product);

    initial begin
        $readmemh(FC_WEIGHTS_FILE, weights);
        $readmemh(FC_BIASES_FILE, biases);
        $readmemh("gelu.mem", gelu_table);
    end

    function automatic signed [WIDTH-1:0] gelu_lookup(input logic signed [WIDTH-1:0] x);
        integer lut_index;
        begin
            if (x < GELU_OFFSET)
                gelu_lookup = gelu_table[0];
            else if (x > -GELU_OFFSET)
                gelu_lookup = gelu_table[GELU_ENTRIES-1];
            else begin
                lut_index = (x - GELU_OFFSET) >>> GELU_SHIFT;
                gelu_lookup = gelu_table[lut_index];
            end
        end
    endfunction

    always_comb begin
        start_ready = (state == IDLE);
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            state <= IDLE;
            input_index <= '0;
            fc_row_index <= '0;
            proj_row_index <= '0;
            activation_index <= '0;
            weight_index <= '0;
            accumulator <= '0;
            output_valid <= 1'b0;
            output_index <= '0;
            output_data <= '0;
            done <= 1'b0;
            for (copy_index = 0; copy_index < FC_IN; copy_index = copy_index + 1)
                input_latched[copy_index] <= '0;
            for (copy_index = 0; copy_index < PROJ_OUT; copy_index = copy_index + 1)
                residual_latched[copy_index] <= '0;
            for (copy_index = 0; copy_index < FC_OUT; copy_index = copy_index + 1)
                hidden_buffer[copy_index] <= '0;
        end else begin
            done <= 1'b0;
            case (state)
                IDLE: begin
                    output_valid <= 1'b0;
                    if (start) begin
                        for (copy_index = 0; copy_index < FC_IN; copy_index = copy_index + 1)
                            input_latched[copy_index] <=
                                $signed(input_vector[copy_index*WIDTH +: WIDTH]);
                        for (copy_index = 0; copy_index < PROJ_OUT; copy_index = copy_index + 1)
                            residual_latched[copy_index] <=
                                $signed(residual_vector[copy_index*WIDTH +: WIDTH]);
                        input_index <= '0;
                        fc_row_index <= '0;
                        weight_index <= '0;
                        accumulator <= $signed(biases[0]) <<< FRAC_BITS;
                        state <= FC_COMPUTE;
                    end
                end
                FC_COMPUTE: begin
                    weight_index <= weight_index + 1'b1;
                    if (input_index == FC_IN - 1) begin
                        hidden_buffer[fc_row_index] <= $signed(accumulated) >>> FRAC_BITS;
                        if (fc_row_index == FC_OUT - 1) begin
                            activation_index <= '0;
                            state <= ACTIVATE;
                        end else begin
                            fc_row_index <= fc_row_index + 1'b1;
                            input_index <= '0;
                            accumulator <= $signed(biases[fc_row_index + 1'b1]) <<< FRAC_BITS;
                        end
                    end else begin
                        accumulator <= accumulated;
                        input_index <= input_index + 1'b1;
                    end
                end
                ACTIVATE: begin
                    hidden_buffer[activation_index] <= gelu_lookup(hidden_buffer[activation_index]);
                    if (activation_index == FC_OUT - 1) begin
                        proj_row_index <= '0;
                        input_index <= '0;
                        weight_index <= FC_WEIGHT_COUNT;
                        accumulator <= $signed(biases[FC_OUT]) <<< FRAC_BITS;
                        state <= PROJ_COMPUTE;
                    end else begin
                        activation_index <= activation_index + 1'b1;
                    end
                end
                PROJ_COMPUTE: begin
                    weight_index <= weight_index + 1'b1;
                    if (input_index == FC_OUT - 1) begin
                        output_data <= ($signed(accumulated) >>> FRAC_BITS) +
                                       $signed(residual_latched[proj_row_index]);
                        output_index <= proj_row_index;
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
                        if (proj_row_index == PROJ_OUT - 1) begin
                            done <= 1'b1;
                            state <= IDLE;
                        end else begin
                            proj_row_index <= proj_row_index + 1'b1;
                            input_index <= '0;
                            accumulator <= $signed(biases[FC_OUT + proj_row_index + 1'b1]) <<< FRAC_BITS;
                            state <= PROJ_COMPUTE;
                        end
                    end
                end
                default: state <= IDLE;
            endcase
        end
    end
endmodule
