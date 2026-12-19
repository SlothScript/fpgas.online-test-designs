// llm_wb.sv — Wishbone slave wrapper that puts one TinyStories decoder block
// (streaming_decoder_block, the design verified bit-exact against the GraphIR
// interpreter by scripts/verify_tinystories_streaming_decoder_block.sh) behind
// the SoC's PCIe BAR0 window.
//
// Register map (byte offsets inside the 64 KiB region; wishbone word addresses
// are byte offsets >> 2):
//
//   0x0000 CTRL   (write) bit0: start (pulse, accepted when idle and start_ready)
//                       bit1: clear the done sticky flag
//   0x0004 STATUS (read)  bit0: busy, bit1: done sticky, bit2: start_ready
//   0x1000 IN     832 x 32-bit words, word i = residual token i/64, lane i%64,
//                 WIDTH-bit two's complement in the low bits (write before start)
//   0x2000 OUT    832 x 32-bit words, same layout, written by the engine
//                 (read after done; the block's output index is
//                 {token, lane} = token*64 + lane, matching the testbench's
//                 expected.mem ordering)
//
// One 32-bit transfer per wishbone cycle pair (one wait state), which is all
// the PCIe bridge needs: the whole run is 832 writes + 832 reads.

`default_nettype none

module llm_wb #(
    parameter integer WIDTH = 18,
    parameter integer FRAC_BITS = 12,
    parameter integer SEQUENCE_LENGTH = 13,
    parameter integer HIDDEN_SIZE = 64,
    parameter integer FC_OUT = 256,
    parameter integer EPSILON_RAW = 1,
    parameter integer N = SEQUENCE_LENGTH * HIDDEN_SIZE,
    parameter integer TOKEN_INDEX_WIDTH = (SEQUENCE_LENGTH <= 2) ? 1 : $clog2(SEQUENCE_LENGTH),
    parameter integer INDEX_WIDTH = (HIDDEN_SIZE <= 2) ? 1 : $clog2(HIDDEN_SIZE),
    parameter integer OUTPUT_INDEX_WIDTH = TOKEN_INDEX_WIDTH + INDEX_WIDTH,
    parameter integer IDX_WIDTH = $clog2(N),
    parameter integer ADR_WIDTH = 14
) (
    input  wire clk,
    input  wire rst,
    input  wire        wb_cyc,
    input  wire        wb_stb,
    input  wire        wb_we,
    input  wire [ADR_WIDTH-1:0] wb_adr,
    input  wire [31:0] wb_dat_w,
    output reg  [31:0] wb_dat_r,
    output reg         wb_ack
);
    localparam [ADR_WIDTH-1:0] CTRL_ADR   = 14'h000;
    localparam [ADR_WIDTH-1:0] STATUS_ADR = 14'h001;
    localparam [ADR_WIDTH-1:0] IN_BASE    = 14'h400;  // byte 0x1000
    localparam [ADR_WIDTH-1:0] OUT_BASE   = 14'h800;  // byte 0x2000

    reg [WIDTH-1:0] in_mem  [0:N-1];
    reg [WIDTH-1:0] out_mem [0:N-1];

    reg start_pulse;
    reg busy;
    reg done_sticky;

    wire start_ready;
    wire engine_done;
    wire output_valid;
    wire [OUTPUT_INDEX_WIDTH-1:0] output_index;
    wire signed [WIDTH-1:0] output_data;

    // The engine sees the whole residual stream as one flat vector, packed
    // token-major/lane-minor exactly like the testbench's `packed` literal.
    wire [N*WIDTH-1:0] residual_vectors;
    genvar g;
    generate
        for (g = 0; g < N; g = g + 1) begin : g_pack
            assign residual_vectors[g*WIDTH +: WIDTH] = in_mem[g];
        end
    endgenerate

    streaming_decoder_block #(
        .WIDTH(WIDTH),
        .FRAC_BITS(FRAC_BITS),
        .SEQUENCE_LENGTH(SEQUENCE_LENGTH),
        .HIDDEN_SIZE(HIDDEN_SIZE),
        .FC_OUT(FC_OUT),
        .EPSILON_RAW(EPSILON_RAW)
    ) engine (
        .clk(clk),
        .rst(rst),
        .start(start_pulse),
        .start_ready(start_ready),
        .residual_vectors(residual_vectors),
        .output_ready(1'b1),
        .output_valid(output_valid),
        .output_index(output_index),
        .output_data(output_data),
        .done(engine_done)
    );

    wire [ADR_WIDTH-1:0] in_word  = wb_adr - IN_BASE;
    wire [ADR_WIDTH-1:0] out_word = wb_adr - OUT_BASE;
    wire in_sel  = (wb_adr >= IN_BASE)  && ({18'd0, wb_adr} < (32'd0 + IN_BASE + N));
    wire out_sel = (wb_adr >= OUT_BASE) && ({18'd0, wb_adr} < (32'd0 + OUT_BASE + N));

    // Read mux: registered onto wb_dat_r in the same cycle wb_ack is raised.
    reg [31:0] rdata;
    always @* begin
        rdata = 32'd0;
        case (wb_adr)
            CTRL_ADR:   rdata = {29'd0, start_ready, done_sticky, busy};
            STATUS_ADR: rdata = {29'd0, start_ready, done_sticky, busy};
            default: begin
                if (in_sel)  rdata = {{(32-WIDTH){1'b0}}, in_mem[in_word[IDX_WIDTH-1:0]]};
                if (out_sel) rdata = {{(32-WIDTH){1'b0}}, out_mem[out_word[IDX_WIDTH-1:0]]};
            end
        endcase
    end

    always @(posedge clk) begin
        if (rst) begin
            wb_ack       <= 1'b0;
            wb_dat_r     <= 32'd0;
            start_pulse  <= 1'b0;
            busy         <= 1'b0;
            done_sticky  <= 1'b0;
        end else begin
            start_pulse <= 1'b0;
            wb_ack      <= wb_cyc & wb_stb & ~wb_ack;

            if (wb_cyc & wb_stb & ~wb_ack) begin
                if (wb_we) begin
                    if (wb_adr == CTRL_ADR) begin
                        if (wb_dat_w[1]) done_sticky <= 1'b0;
                        if (wb_dat_w[0] && !busy && start_ready) begin
                            start_pulse <= 1'b1;
                            busy        <= 1'b1;
                            done_sticky <= 1'b0;
                        end
                    end else if (in_sel) begin
                        in_mem[in_word[IDX_WIDTH-1:0]] <= wb_dat_w[WIDTH-1:0];
                    end
                end else begin
                    wb_dat_r <= rdata;
                end
            end

            if (output_valid) out_mem[output_index] <= output_data;

            if (engine_done) begin
                busy        <= 1'b0;
                done_sticky <= 1'b1;
            end
        end
    end
endmodule

`default_nettype wire
