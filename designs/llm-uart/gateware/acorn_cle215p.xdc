# SQRL Acorn CLE-215+ (xc7a200t-fbg484-3) constraints for the standalone
# decoder-block bring-up top. Pin map from litex-boards platforms/sqrl_acorn.py.

# Differential 200 MHz board clock on J19/H19 (DIFF_SSTL15).
set_property -dict {PACKAGE_PIN J19 IOSTANDARD DIFF_SSTL15} [get_ports clk_p]
set_property -dict {PACKAGE_PIN H19 IOSTANDARD DIFF_SSTL15} [get_ports clk_n]
create_clock -period 5.000 [get_ports clk_p]

# NOTE: the 50 MHz derived clock (BUFGCE div-by-4, core/clk_div/O) is the
# real logic clock but nextpnr-xilinx's XDC parser only accepts get_ports /
# get_nets (not get_pins), and rejects -name. Left unconstrained for this
# first bring-up; 50 MHz is trivial for this design (UART is 115200). Add a
# proper generated-clock constraint once the flow is confirmed.

# UART TX: P2 header pin 2 -> ball K2 -> host GPIO15 (LVCMOS33).
set_property -dict {PACKAGE_PIN K2 IOSTANDARD LVCMOS33} [get_ports uart_tx]

# User LEDs (LVCMOS33): G3, H3, G4, H4.
set_property -dict {PACKAGE_PIN G3 IOSTANDARD LVCMOS33} [get_ports led[0]]
set_property -dict {PACKAGE_PIN H3 IOSTANDARD LVCMOS33} [get_ports led[1]]
set_property -dict {PACKAGE_PIN G4 IOSTANDARD LVCMOS33} [get_ports led[2]]
set_property -dict {PACKAGE_PIN H4 IOSTANDARD LVCMOS33} [get_ports led[3]]

# Bank 34 internal reference for SSTL15 inputs (from litex-boards).
set_property INTERNAL_VREF 0.750 [get_iobanks 34]
