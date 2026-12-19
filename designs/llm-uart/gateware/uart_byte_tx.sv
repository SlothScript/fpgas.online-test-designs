// Minimal 8N1 UART transmitter for the Acorn bring-up wrapper.
//
// One byte in, one byte on the wire: start bit, 8 data bits LSB first,
// stop bit. `busy` is high from the accepted `start` pulse until the stop
// bit completes; assert `start` for exactly one cycle while `busy` is low.
// The Acorn's P2 serial (FPGA ball K2 -> host GPIO15) is the destination.
module uart_byte_tx #(
    parameter integer CLK_HZ = 50_000_000,
    parameter integer BAUD   = 115_200
) (
    input  logic       clk,
    input  logic       rst,
    input  logic [7:0] data,
    input  logic       start,
    output logic       busy,
    output logic       tx
);
  localparam integer DIV = CLK_HZ / BAUD;
  localparam integer CNT_W = (DIV <= 2) ? 1 : $clog2(DIV);
  localparam [CNT_W-1:0] DIV_M1 = DIV - 1;

  logic [CNT_W-1:0] baud_cnt;
  logic [3:0]       bit_index;  // 0 = start bit, 1..8 = data, 9 = stop
  logic [9:0]       shifter;    // {stop, data[7:0], start}

  always_ff @(posedge clk) begin
    if (rst) begin
      tx        <= 1'b1;
      busy      <= 1'b0;
      baud_cnt  <= '0;
      bit_index <= '0;
      shifter   <= '1;
    end else if (!busy) begin
      tx <= 1'b1;
      if (start) begin
        shifter   <= {1'b1, data, 1'b0};
        bit_index <= 4'd0;
        baud_cnt  <= DIV_M1;
        busy      <= 1'b1;
        tx        <= 1'b0;  // start bit begins immediately
      end
    end else if (baud_cnt == '0) begin
      baud_cnt <= DIV_M1;
      if (bit_index == 4'd9) begin
        busy <= 1'b0;       // stop bit finished
        tx   <= 1'b1;
      end else begin
        bit_index <= bit_index + 4'd1;
        tx        <= shifter[1];
        shifter   <= {1'b1, shifter[9:1]};
      end
    end else begin
      baud_cnt <= baud_cnt - 1'b1;
    end
  end
endmodule
