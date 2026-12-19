// Board top for the SQRL Acorn CLE-215+ (xc7a200t-fbg484-3): differential
// 200 MHz board clock (J19/H19) -> 50 MHz on a global buffer, then the
// standalone block wrapper. UART TX is P2 pin 2 (ball K2 -> host GPIO15).
//
// The 50 MHz choice is a deliberately relaxed first-bring-up timing budget
// (20 ns); tighten with an MMCM once place-and-route reports slack.
// Constraints: acorn_cle215p.xdc.
module fpga_xilinx_top #(
    parameter integer CLK_HZ = 50_000_000,
    parameter integer BAUD   = 115_200
) (
    input  logic       clk_p,
    input  logic       clk_n,
    output logic       uart_tx,
    output logic [3:0] led
);
  logic clk200, clk50;

  IBUFDS clk_buf (.I(clk_p), .IB(clk_n), .O(clk200));

  // Divide by 4: CE high 1 cycle in 4; BUFGCE latches CE while the clock is
  // low, so the gated output is glitch-free.
  logic [1:0] div = 2'd0;
  always_ff @(posedge clk200) div <= div + 2'd1;
  BUFGCE clk_div (.I(clk200), .CE(div == 2'd0), .O(clk50));

  block_uart_top #(.CLK_HZ(CLK_HZ), .BAUD(BAUD)) core (
    .clk(clk50), .uart_tx(uart_tx), .led(led)
  );
endmodule
