check_cov -init -model all -type all
analyze -sv run/aes_192/expand_key_type_A_192_w_assertions_hier_1.sv
elaborate -top expand_key_type_A_192
clock clk
reset rst
get_design_info
check_cov -measure
check_cov -report
exit
