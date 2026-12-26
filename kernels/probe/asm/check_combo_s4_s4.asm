//.kernel _ZTSZL11check_comboILN4sycl3_V13ext5intel5esimd3xmx18dpas_argument_typeE6ELS6_6EiEvRNS1_5queueEimEUlNS1_2idILi1EEEE_
//.platform XE2
//.thread_config numGRF=128, numAcc=4, numSWSB=16
//.options_string "-enablePreemptionR0Only -enableHalfLSC -dumpcommonisa -output -binary -abiver 2 -samplerHeaderWA "
//.full_options "-samplerHeaderWA -enablePreemptionR0Only -abiver 2 -output -binary -dumpcommonisa -enableHalfLSC "
//.instCount 76
//.RA type	LOCAL_ROUND_ROBIN_BC_RA
//.git-hash c4270ed0de308e839ce736e7d410cbc8b02cab58

//.declare BuiltInR0 (0)  rf=r size=64 type=ud align=32 words (r0.0) IsBuiltin
//.declare  (1)  rf=r size=64 type=ud align=32 words (r3.0) IsBuiltin
//.declare BuiltinA0 (2)  rf=a size=4 type=ud align=1 words (a0.0) IsBuiltin
//.declare BuiltinA0Dot2 (3)  rf=a size=4 type=ud align=1 words (a0.2) IsBuiltin
//.declare BuiltinSR0Dot1 (5)  rf=r size=4 type=ud align=2 words IsBuiltin
//.declare %null (10)  rf=r size=4 type=ud align=2 words
//.declare %local_id_x (13)  rf=r size=4 type=ud align=2 words (r3.4)
//.declare %local_id_y (14)  rf=r size=4 type=ud align=2 words (r3.5)
//.declare %local_size_x (15)  rf=r size=4 type=ud align=2 words (r3.0)
//.declare %local_size_y (16)  rf=r size=4 type=ud align=2 words (r3.1)
//.declare %group_id_x (17)  rf=r size=4 type=ud align=2 words (r0.1)
//.declare %group_id_y (18)  rf=r size=4 type=ud align=2 words (r0.6)
//.declare %group_id_z (19)  rf=r size=4 type=ud align=2 words (r0.7)
//.declare %group_count_x (20)  rf=r size=4 type=ud align=2 words (r3.2)
//.declare %group_count_y (21)  rf=r size=4 type=ud align=2 words (r3.3)
//.declare %tsc (22)  rf=r size=20 type=ud align=2 words
//.declare %arg (23)  rf=r size=0 type=ud align=32 words (r26.0)
//.declare %retval (24)  rf=r size=0 type=ud align=32 words (r26.0) Output
//.declare %sp (25)  rf=r size=8 type=uq align=4 words (r127.3)
//.declare %fp (26)  rf=r size=8 type=uq align=4 words (r127.2)
//.declare %sr0 (27)  rf=r size=16 type=ud align=2 words
//.declare %cr0 (28)  rf=r size=12 type=ud align=2 words
//.declare %ce0 (29)  rf=r size=4 type=ud align=2 words
//.declare %dbg0 (30)  rf=r size=8 type=ud align=2 words
//.declare implBufPtr (32)  rf=r size=8 type=uq align=4 words (r126.0)
//.declare localIdBufPtr (33)  rf=r size=8 type=uq align=4 words (r126.3)
//.declare %msg0 (34)  rf=r size=12 type=ud align=2 words
//.declare %scratchloc (35)  rf=r size=8 type=uq align=4 words (s0.7)
//.declare V32 (40)  rf=r size=6 type=w align=1 words (r1.0)
//.declare V33 (41)  rf=r size=12 type=d align=2 words (r2.0)
//.declare V34 (42)  rf=r size=8 type=q align=4 words (r2.2)
//.declare V38 (46)  rf=r size=128 type=d align=32 words (r4.0)
//.declare V39 (47)  rf=r size=8 type=uq align=4 words (r2.3)
//.declare V40 (48)  rf=r size=8 type=q align=4 words (r1.1)
//.declare V41 (49)  rf=r size=32 type=d align=32 words (r6.0)
//.declare V42 (50)  rf=r size=128 type=q align=32 words (r7.0)
//.declare V43 (51)  rf=r size=128 type=q align=32 words (r9.0)
//.declare V44 (52)  rf=r size=128 type=q align=32 words (r11.0)
//.declare V45 (53)  rf=r size=128 type=q align=32 words (r13.0)
//.declare V46 (54)  rf=r size=128 type=q align=32 words (r15.0)
//.declare V47 (55)  rf=r size=128 type=q align=32 words (r17.0)
//.declare V48 (56)  rf=r size=128 type=q align=32 words (r19.0)
//.declare V49 (57)  rf=r size=128 type=q align=32 words (r21.0)
//.declare V50 (58)  rf=r size=256 type=q align=32 words (r23.0)
//.declare V51 (59)  rf=r size=256 type=q align=32 words (r27.0)
//.declare V52 (60)  rf=r size=256 type=q align=32 words (r31.0)
//.declare V53 (61)  rf=r size=256 type=q align=32 words (r35.0)
//.declare V54 (62)  rf=r size=512 type=d align=32 words (r39.0)
//.declare V55 (63)  rf=r size=8 type=uq align=4 words (r2.4)
//.declare V56 (64)  rf=r size=8 type=q align=4 words (r1.2)
//.declare V57 (65)  rf=r size=256 type=q align=32 words (r47.0)
//.declare V58 (66)  rf=r size=256 type=q align=32 words (r51.0)
//.declare V59 (67)  rf=r size=256 type=d align=32 words (r59.0)
//.declare V60 (68)  rf=r size=8 type=uq align=4 words (r2.5)
//.declare V61 (69)  rf=r size=8 type=q align=4 words (r1.3)
//.declare V62 (70)  rf=r size=8 type=q align=32 words (r55.0)
//.declare V63 (71)  rf=r size=512 type=d align=32 words (r64.0)
//.declare V64 (72)  rf=r size=8 type=uq align=4 words (r2.6)
//.declare V65 (73)  rf=r size=8 type=q align=32 words (r56.0)
//.declare V66 (74)  rf=r size=512 type=d align=32 words (r72.0)
//.declare V67 (75)  rf=r size=8 type=uq align=4 words (r2.7)
//.declare V68 (76)  rf=r size=8 type=q align=32 words (r57.0)
//.declare V69 (77)  rf=r size=128 type=ud alias=V38+0 align=32 words (r4.0)
//.declare V70 (78)  rf=r size=12 type=ud alias=V33+0 align=2 words (r2.0)
//.declare V72 (80)  rf=r size=8 type=d alias=V61+0 align=2 words (r1.6)
//.declare V73 (81)  rf=r size=8 type=q alias=V61+0 align=4 words (r1.3)
//.declare V74 (82)  rf=r size=6 type=uw alias=V32+0 align=1 words (r1.0)
//.declare V75 (83)  rf=r size=8 type=q alias=V40+0 align=4 words (r1.1)
//.declare V76 (84)  rf=r size=8 type=q alias=V39+0 align=4 words (r2.3)
//.declare V77 (85)  rf=r size=32 type=d alias=V41+0 align=2 words (r6.0)
//.declare V78 (86)  rf=r size=128 type=q alias=V42+0 align=32 words (r7.0)
//.declare V79 (87)  rf=r size=128 type=q alias=V43+0 align=32 words (r9.0)
//.declare V80 (88)  rf=r size=128 type=q alias=V44+0 align=32 words (r11.0)
//.declare V81 (89)  rf=r size=128 type=q alias=V45+0 align=32 words (r13.0)
//.declare V82 (90)  rf=r size=128 type=q alias=V46+0 align=32 words (r15.0)
//.declare V83 (91)  rf=r size=128 type=q alias=V47+0 align=32 words (r17.0)
//.declare V84 (92)  rf=r size=128 type=q alias=V48+0 align=32 words (r19.0)
//.declare V85 (93)  rf=r size=128 type=q alias=V49+0 align=32 words (r21.0)
//.declare V86 (94)  rf=r size=256 type=q alias=V50+0 align=32 words (r23.0)
//.declare V87 (95)  rf=r size=256 type=q alias=V51+0 align=32 words (r27.0)
//.declare V88 (96)  rf=r size=256 type=q alias=V52+0 align=32 words (r31.0)
//.declare V89 (97)  rf=r size=256 type=q alias=V53+0 align=32 words (r35.0)
//.declare V90 (98)  rf=r size=256 type=uq alias=V50+0 align=32 words (r23.0)
//.declare V91 (99)  rf=r size=256 type=uq alias=V51+0 align=32 words (r27.0)
//.declare V92 (100)  rf=r size=256 type=uq alias=V52+0 align=32 words (r31.0)
//.declare V93 (101)  rf=r size=256 type=uq alias=V53+0 align=32 words (r35.0)
//.declare V94 (102)  rf=r size=8 type=q alias=V56+0 align=4 words (r1.2)
//.declare V95 (103)  rf=r size=8 type=q alias=V55+0 align=4 words (r2.4)
//.declare V96 (104)  rf=r size=256 type=q alias=V57+0 align=32 words (r47.0)
//.declare V97 (105)  rf=r size=256 type=q alias=V58+0 align=32 words (r51.0)
//.declare V98 (106)  rf=r size=256 type=uq alias=V57+0 align=32 words (r47.0)
//.declare V99 (107)  rf=r size=256 type=uq alias=V58+0 align=32 words (r51.0)
//.declare V100 (108)  rf=r size=8 type=q alias=V62+0 align=4 words (r55.0)
//.declare V101 (109)  rf=r size=8 type=q alias=V60+0 align=4 words (r2.5)
//.declare V102 (110)  rf=r size=8 type=uq alias=V62+0 align=4 words (r55.0)
//.declare V103 (111)  rf=r size=512 type=d alias=V63+0 align=32 words (r64.0)
//.declare V104 (112)  rf=r size=8 type=q alias=V65+0 align=4 words (r56.0)
//.declare V105 (113)  rf=r size=8 type=q alias=V64+0 align=4 words (r2.6)
//.declare V106 (114)  rf=r size=8 type=uq alias=V65+0 align=4 words (r56.0)
//.declare V107 (115)  rf=r size=512 type=d alias=V66+0 align=32 words (r72.0)
//.declare V108 (116)  rf=r size=8 type=q alias=V68+0 align=4 words (r57.0)
//.declare V109 (117)  rf=r size=8 type=q alias=V67+0 align=4 words (r2.7)
//.declare V110 (118)  rf=r size=8 type=uq alias=V68+0 align=4 words (r57.0)
//.declare  (119)  rf=r size=64 type=ud align=32 words (r127.0)
//.declare  (120)  rf=r size=16 type=w align=16 words (r1.16)
//.declare  (121)  rf=r size=64 type=ud align=32 words (r58.0)
//.declare r0 (137)  rf=r size=64 type=ud align=32 words (r0.0)
//.declare rtmp (138)  rf=r size=64 type=ud align=32 words (r127.0)
//.declare  (139)  rf=r size=64 type=ud align=32 words (r1.0)
//.declare  (140)  rf=r size=64 type=ud align=32 words (r2.0)

// .inputs
// +----------+----------+--------+----------+------------------+
// | id       | type     |  bytes | at       | from             |
// +----------+----------+--------+----------+------------------+
// | V32      | :w x 3   |    0x6 | r1       | pti[tid]+0x0     |
// | V33      | :d x 3   |    0xC | r2       | cti+0x0          |
// | V34      | :q       |    0x8 | r2+0x10  | cti+0x10         |
// | V39      | :uq      |    0x8 | r2+0x18  | cti+0x18         |
// | V55      | :uq      |    0x8 | r2+0x20  | cti+0x20         |
// | V60      | :uq      |    0x8 | r2+0x28  | cti+0x28         |
// | V64      | :uq      |    0x8 | r2+0x30  | cti+0x30         |
// | V67      | :uq      |    0x8 | r2+0x38  | cti+0x38         |
// +----------+----------+--------+----------+------------------+


// B000: Preds:{},  Succs:{B001}
per_thread_prolog:
(W)     mov (16|M0)              r127.0<1>:ud  0x0:ud                              {A@1}             //  ALU pipe: int; 
(W)     and (1|M0)               r127.2<1>:ud  r0.0<0;1,0>:ud    0xFFFFFFC0:ud                       //  ALU pipe: int; 
(W)     and (1|M0)               r127.0<1>:uw  r0.4<0;1,0>:uw    0xFF:uw                             //  ALU pipe: int; 
(W)     add (1|M0)               r127.2<1>:ud  r127.2<0;1,0>:ud  0x40:ud              {I@2}          //  ALU pipe: int; 
(W)     mad (1|M0)               r127.0<1>:ud  r127.2<0;0>:ud    r127.0<0;0>:uw    0x40:uw              {I@1} //  ALU pipe: int; 
(W)     load.ugm.d32x16t.a32.ca.cc (1|M0)  r1:1 bti[255][r127:1]   {A@1,$0} // ex_desc:0xFF000000; desc:0x6219D500 // 
        nop                                                                                          // 
        nop                                                                                          // 
// B001: Preds:{B000},  Succs:{B002}
// cross_thread_prolog:
(W)     and (1|M0)               r127.0<1>:ud  r0.0<0;1,0>:ud    0xFFFFFFC0:ud              {$0.src} //  ALU pipe: int; 
(W)     load.ugm.d32x16t.a32.ca.cc (1|M0)  r2:1 bti[255][r127:1]   {A@1,$1} // ex_desc:0xFF000000; desc:0x6219D500 // 
// B002: Preds:{B001},  Succs:{}
// _ZTSZL11check_comboILN4sycl3_V13ext5intel5esimd3xmx18dpas_argument_typeE6ELS6_6EiEvRNS1_5queueEimEUlNS1_2idILi1EEEE__BB_0:
(W)     mov (16|M0)              r3.0<1>:ud    r0.0<1;1,0>:ud                                        //  ALU pipe: int; $1
        and (1|M0)               cr0.0<1>:ud   cr0.0<0;1,0>:ud   -1073743089:d               {A@1}   // $1
        or (1|M0)                cr0.0<1>:ud   cr0.0<0;1,0>:ud   1073743040:d               {A@1}    // $2
        mul (1|M0)               acc0.0<1>:ud  r2.0<0;1,0>:ud    r0.2<0;1,0>:uw   {A@1,$1.dst}       //  ALU pipe: int; $4
        mach (1|M0)              r5.0<1>:ud    r2.0<0;1,0>:ud    r0.1<0;1,0>:ud   {Compacted}        //  ALU pipe: int; 
        mov (8|M0)               r1.16<1>:w    0x76543210:v                               {$0.dst}   //  ALU pipe: int; $11
        mov (1|M0)               r4.0<1>:ud    acc0.0<0;1,0>:ud                 {Compacted}          //  ALU pipe: int; 
        mov (1|M0)               r1.7<1>:d     r5.0<0;1,0>:d                    {I@3}                //  ALU pipe: int; $6
        mov (1|M0)               r1.6<1>:d     r4.0<0;1,0>:d                    {I@2}                //  ALU pipe: int; $5
        mul (8|M0)               r6.0<1>:d     r1.16<1;1,0>:w    4:w                                 //  ALU pipe: int; $11
        add (1|M0)               r1.3<1>:q     r1.3<0;1,0>:q     r1.0<0;1,0>:uw   {I@2}              //  ALU pipe: int; $7
        mov (8|M0)               r58.0<2>:ud   r6.0<1;1,0>:ud                   {I@2}                //  ALU pipe: int; $12
        shl (1|M0)               r1.1<1>:q     r1.3<0;1,0>:q     9:w               {I@2}             //  ALU pipe: int; $8
        shl (1|M0)               r1.2<1>:q     r1.3<0;1,0>:q     8:w                                 //  ALU pipe: int; $40
        shl (1|M0)               r1.3<1>:q     r1.3<0;1,0>:q     7:w                                 //  ALU pipe: int; $48
        mov (8|M0)               r7.0<1>:q     r58.0<2;1,0>:d                   {I@4}                //  ALU pipe: int; $12
        add (8|M0)               r8.0<1>:q     r58.0<2;1,0>:d    32:w                                //  ALU pipe: int; $13
        add (8|M0)               r9.0<1>:q     r58.0<2;1,0>:d    64:w                                //  ALU pipe: int; $14
        add (8|M0)               r10.0<1>:q    r58.0<2;1,0>:d    96:w                                //  ALU pipe: int; $15
        add (8|M0)               r11.0<1>:q    r58.0<2;1,0>:d    128:w                               //  ALU pipe: int; $16
        add (8|M0)               r12.0<1>:q    r58.0<2;1,0>:d    160:w                               //  ALU pipe: int; $17
        add (8|M0)               r13.0<1>:q    r58.0<2;1,0>:d    192:w                               //  ALU pipe: int; $18
        add (8|M0)               r14.0<1>:q    r58.0<2;1,0>:d    224:w                               //  ALU pipe: int; $19
        add (8|M0)               r15.0<1>:q    r58.0<2;1,0>:d    256:w                               //  ALU pipe: int; $20
        add (8|M0)               r16.0<1>:q    r58.0<2;1,0>:d    288:w                               //  ALU pipe: int; $21
        add (8|M0)               r17.0<1>:q    r58.0<2;1,0>:d    320:w                               //  ALU pipe: int; $22
        add (8|M0)               r18.0<1>:q    r58.0<2;1,0>:d    352:w                               //  ALU pipe: int; $23
        add (8|M0)               r19.0<1>:q    r58.0<2;1,0>:d    384:w                               //  ALU pipe: int; $24
        add (8|M0)               r20.0<1>:q    r58.0<2;1,0>:d    416:w                               //  ALU pipe: int; $25
        add (8|M0)               r21.0<1>:q    r58.0<2;1,0>:d    448:w                               //  ALU pipe: int; $26
        add (8|M0)               r22.0<1>:q    r58.0<2;1,0>:d    480:w                               //  ALU pipe: int; $27
        add (1|M0)               r1.1<1>:q     r2.3<0;1,0>:q     r1.1<0;1,0>:q                       //  ALU pipe: int; $9
        add (1|M0)               r1.2<1>:q     r2.4<0;1,0>:q     r1.2<0;1,0>:q                       //  ALU pipe: int; $41
        shl (1|M0)               r1.3<1>:q     r1.3<0;1,0>:q     2:w                                 //  ALU pipe: int; $49
        add (16|M0)              r23.0<1>:q    r1.1<0;1,0>:q     r7.0<1;1,0>:q    {Compacted,I@3}    //  ALU pipe: int; $28
        add (16|M0)              r25.0<1>:q    r1.1<0;1,0>:q     r9.0<1;1,0>:q    {Compacted}        //  ALU pipe: int; $29
        add (16|M0)              r27.0<1>:q    r1.1<0;1,0>:q     r11.0<1;1,0>:q   {Compacted}        //  ALU pipe: int; $30
        add (16|M0)              r29.0<1>:q    r1.1<0;1,0>:q     r13.0<1;1,0>:q   {Compacted}        //  ALU pipe: int; $31
        add (16|M0)              r31.0<1>:q    r1.1<0;1,0>:q     r15.0<1;1,0>:q   {Compacted}        //  ALU pipe: int; $32
        add (16|M0)              r33.0<1>:q    r1.1<0;1,0>:q     r17.0<1;1,0>:q   {Compacted}        //  ALU pipe: int; $33
        add (16|M0)              r35.0<1>:q    r1.1<0;1,0>:q     r19.0<1;1,0>:q   {Compacted}        //  ALU pipe: int; $34
        add (16|M0)              r37.0<1>:q    r1.1<0;1,0>:q     r21.0<1;1,0>:q   {Compacted}        //  ALU pipe: int; $35
        add (16|M0)              r47.0<1>:q    r1.2<0;1,0>:q     r7.0<1;1,0>:q    {Compacted,I@7}    //  ALU pipe: int; $42
        add (16|M0)              r49.0<1>:q    r1.2<0;1,0>:q     r9.0<1;1,0>:q    {Compacted}        //  ALU pipe: int; $43
        add (16|M0)              r51.0<1>:q    r1.2<0;1,0>:q     r11.0<1;1,0>:q   {Compacted}        //  ALU pipe: int; $44
        add (16|M0)              r53.0<1>:q    r1.2<0;1,0>:q     r13.0<1;1,0>:q   {Compacted}        //  ALU pipe: int; $45
        add (1|M0)               r55.0<1>:q    r2.5<0;1,0>:q     r1.3<0;1,0>:q                       //  ALU pipe: int; $50
        load.ugm.d32.a64 (32|M0)  r39:2         [r23:4]            {$2} // ex_desc:0x0; desc:0x8200580 // $36
        load.ugm.d32.a64 (32|M0)  r41:2         [r27:4]            {I@7,$3} // ex_desc:0x0; desc:0x8200580 // $37
        load.ugm.d32.a64 (32|M0)  r43:2         [r31:4]            {I@7,$4} // ex_desc:0x0; desc:0x8200580 // $38
        load.ugm.d32.a64 (32|M0)  r45:2         [r35:4]            {I@6,$5} // ex_desc:0x0; desc:0x8200580 // $39
        load.ugm.d32.a64 (32|M0)  r59:2         [r47:4]            {I@4,$6} // ex_desc:0x0; desc:0x8200580 // $46
        load.ugm.d32.a64 (32|M0)  r61:2         [r51:4]            {I@2,$7} // ex_desc:0x0; desc:0x8200580 // $47
        load.ugm.d32x64t.a64 (1|M0)  r64:4      [r55:1]            {I@1,$8} // ex_desc:0x0; desc:0x240F580 // $51
        load.ugm.d32x64t.a64 (1|M0)  r68:4      [r55:1+0x100]      {$9} // ex_desc:0x100000; desc:0x240F580 // $52
(W)     mov (16|M0)              r127.0<1>:ud  r3.0<1;1,0>:ud                   {Compacted}          //  ALU pipe: int; $61
        add (1|M0)               r56.0<1>:q    r2.6<0;1,0>:q     r1.3<0;1,0>:q    {Compacted}        //  ALU pipe: int; $54
        add (1|M0)               r57.0<1>:q    r2.7<0;1,0>:q     r1.3<0;1,0>:q                       //  ALU pipe: int; $58
        sync.allwr                           ($3,$4,$5,$6,$7,$8,$9)                                  // $57
        dpas.8x8 (16|M0)         r72:d         null:d            r39:s4            r59.0:s4         {Atomic,$2.dst} // $57
        dpas.8x8 (16|M0)         r64:d         r64:d             r39:s4            r59.0:s4         {$2} // $53
        store.ugm.d32x64t.a64 (1|M0)  [r56:1]   r64:4              {I@2,$2} // ex_desc:0x0; desc:0x200F584 // $55
        store.ugm.d32x64t.a64 (1|M0)  [r56:1+0x100] r68:4          {$10} // ex_desc:0x100000; desc:0x200F584 // $56
        store.ugm.d32x64t.a64 (1|M0)  [r57:1]   r72:4              {I@1,$11} // ex_desc:0x0; desc:0x200F584 // $59
        store.ugm.d32x64t.a64 (1|M0)  [r57:1+0x100] r76:4          {$12} // ex_desc:0x100000; desc:0x200F584 // $60
(W)     send.gtwy (1|M0)         null     r127  null:0  0x0            0x02000010           {EOT,$13} // wr:1+0, rd:0; end of thread // $61


//.BankConflicts: 0
//.ByteRMWs: 0
//


//.numALUInst: 57
//.accSubDef: 0
//.accSubUse: 0
//.accSubCandidateDef: 0
//.accSubCandidateUse: 0
//
//
//.singlePipeAtOneDistNum: 3
//.allAtOneDistNum: 6
//.syncInstCount: 0
//.tokenReuseCount: 0
//.AfterWriteTokenDepCount: 10
//.AfterReadTokenDepCount: 1
