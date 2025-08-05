module expand_key_type_A_192 (clk, rst, in, rcon, out_1, out_2);
    input wire          clk;
    input wire          rst;
    input wire  [191:0] in;
    input wire  [7:0]   rcon;
    output reg  [191:0] out_1;
    output wire [127:0] out_2;

    // Internal signals
    wire       [31:0]  k0, k1, k2, k3, k4, k5, v0, v1, v2, v3;
    reg        [31:0]  k0a, k1a, k2a, k3a, k4a, k5a;
    wire       [31:0]  k0b, k1b, k2b, k3b, k4b, k5b, k6a;

    assign {k0, k1, k2, k3, k4, k5} = in;

    assign v0 = {k0[31:24] ^ rcon, k0[23:0]};
    assign v1 = v0 ^ k1;
    assign v2 = v1 ^ k2;
    assign v3 = v2 ^ k3;

    always @ (posedge clk) 
    begin
        if (rst)
            {k0a, k1a, k2a, k3a, k4a, k5a} <= {32'd0, 32'd0, 32'd0, 32'd0, 32'd0, 32'd0};
        else
            {k0a, k1a, k2a, k3a, k4a, k5a} <= {v0, v1, v2, v3, k4, k5};
    end // end always

    S4 S4_0 (clk, rst, {k5[23:0], k5[31:24]}, k6a);

    assign k0b = k0a ^ k6a;
    assign k1b = k1a ^ k6a;
    assign k2b = k2a ^ k6a;
    assign k3b = k3a ^ k6a;
    assign {k4b, k5b} = {k4a, k5a};

    always @ (posedge clk)
    begin
        if (rst)
            out_1 <= 0;
        else
            out_1 <= {k0b, k1b, k2b, k3b, k4b, k5b};
    end // end always

    assign out_2 = {k0b, k1b, k2b, k3b};

property p1;
    @(posedge clk)
    rst |=> (out_1 == 0 && out_2 == 0);
endproperty

assert property(p1);

property p2;
    @(posedge clk)
    !rst |=> ##[1:$] (out_1 != 0 || out_2 != 0);
endproperty

assert property(p2);

property p5;
    @(posedge clk)
    (!rst && $rose(clk)) |=> ##[1:$] (out_1 === $past(out_1) && out_2 === $past(out_2));
endproperty

assert property(p5);

property p6;
    @(posedge clk)
    !rst |=> ##[1:$] (out_1 != 0 || out_2 != 0);
endproperty

assert property(p6);

property p1_1;
    @(posedge clk) 
    rst |-> ##1 {k0a, k1a, k2a, k3a, k4a, k5a} == {32'd0, 32'd0, 32'd0, 32'd0, 32'd0, 32'd0};
    endproperty
    assert property (p1_1);

property p2_1;
    @(posedge clk) 
    !rst |-> ##1 {k0a, k1a, k2a, k3a, k4a, k5a} == {v0, v1, v2, v3, k4, k5};
    endproperty
    assert property (p2_1);

property p3;
    @(posedge clk) 
    rst |-> ##1 out_1 == 0;
    endproperty
    assert property (p3);

property p4;
    @(posedge clk) 
    !rst |-> ##1 out_1 == {k0b, k1b, k2b, k3b, k4b, k5b};
    endproperty
    assert property (p4);

property p1_2;
   @(posedge clk)
   rst |-> (out_1 == 0) && (out_2 == 0);
   endproperty
   assert property (p1_2);

property p2_2;
   @(posedge clk)
   rst |-> (k0a == 0) && (k1a == 0) && (k2a == 0) && (k3a == 0) && (k4a == 0) && (k5a == 0);
   endproperty
   assert property (p2_2);

property p3_1;
   @(posedge clk)
   !rst |-> (out_1 == {k0b, k1b, k2b, k3b, k4b, k5b});
   endproperty
   assert property (p3_1);

property p4_1;
   @(posedge clk)
   !rst |-> (k0a == v0) && (k1a == v1) && (k2a == v2) && (k3a == v3) && (k4a == k4) && (k5a == k5);
   endproperty
   assert property (p4_1);

property p6_1;
   @(posedge clk)
   (k0b == k0a ^ k6a) && (k1b == k1a ^ k6a) && (k2b == k2a ^ k6a) && (k3b == k3a ^ k6a) && ({k4b, k5b} == {k4a, k5a});
   endproperty
   assert property (p6_1);

endmodule