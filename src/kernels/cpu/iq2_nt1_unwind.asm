OPTION DOTNAME
OPTION CASEMAP:NONE
EXTERN phase1a_iq2_dot_nt1:PROC
EXTERN phase1a_iq2_dot_nt2:PROC
.xdata SEGMENT READONLY ALIGN(4)
ALIGN 4
iq2_unwind_nt1_body LABEL BYTE
DB 1,88,30,0,88,104,1,0,82,120,2,0,76,136,3,0
DB 70,152,4,0,64,168,5,0,58,184,6,0,52,200,7,0
DB 46,216,8,0,37,232,9,0,28,248,10,0,19,1,23,0
DB 12,48,11,80,10,112,9,96,8,192,6,208,4,224,2,240
ALIGN 4
iq2_unwind_nt1_tail0 LABEL BYTE
DB 1,0,8,0,0,48,0,80,0,112,0,96,0,192,0,208
DB 0,224,0,240
ALIGN 4
iq2_unwind_nt1_tail1 LABEL BYTE
DB 1,0,7,0,0,80,0,112,0,96,0,192,0,208,0,224
DB 0,240,0,0
ALIGN 4
iq2_unwind_nt1_tail2 LABEL BYTE
DB 1,0,6,0,0,112,0,96,0,192,0,208,0,224,0,240
ALIGN 4
iq2_unwind_nt1_tail3 LABEL BYTE
DB 1,0,5,0,0,96,0,192,0,208,0,224,0,240,0,0
ALIGN 4
iq2_unwind_nt1_tail4 LABEL BYTE
DB 1,0,4,0,0,192,0,208,0,224,0,240
ALIGN 4
iq2_unwind_nt1_tail5 LABEL BYTE
DB 1,0,3,0,0,208,0,224,0,240,0,0
ALIGN 4
iq2_unwind_nt1_tail6 LABEL BYTE
DB 1,0,2,0,0,224,0,240
ALIGN 4
iq2_unwind_nt1_tail7 LABEL BYTE
DB 1,0,1,0,0,240,0,0
ALIGN 4
iq2_unwind_nt1_tail8 LABEL BYTE
DB 1,0,0,0
ALIGN 4
iq2_unwind_nt2_body LABEL BYTE
DB 1,100,30,0,100,104,5,0,94,120,6,0,88,136,7,0
DB 82,152,8,0,73,168,9,0,64,184,10,0,55,200,11,0
DB 46,216,12,0,37,232,13,0,28,248,14,0,19,1,31,0
DB 12,48,11,80,10,112,9,96,8,192,6,208,4,224,2,240
ALIGN 4
iq2_unwind_nt2_tail0 LABEL BYTE
DB 1,0,8,0,0,48,0,80,0,112,0,96,0,192,0,208
DB 0,224,0,240
ALIGN 4
iq2_unwind_nt2_tail1 LABEL BYTE
DB 1,0,7,0,0,80,0,112,0,96,0,192,0,208,0,224
DB 0,240,0,0
ALIGN 4
iq2_unwind_nt2_tail2 LABEL BYTE
DB 1,0,6,0,0,112,0,96,0,192,0,208,0,224,0,240
ALIGN 4
iq2_unwind_nt2_tail3 LABEL BYTE
DB 1,0,5,0,0,96,0,192,0,208,0,224,0,240,0,0
ALIGN 4
iq2_unwind_nt2_tail4 LABEL BYTE
DB 1,0,4,0,0,192,0,208,0,224,0,240
ALIGN 4
iq2_unwind_nt2_tail5 LABEL BYTE
DB 1,0,3,0,0,208,0,224,0,240,0,0
ALIGN 4
iq2_unwind_nt2_tail6 LABEL BYTE
DB 1,0,2,0,0,224,0,240
ALIGN 4
iq2_unwind_nt2_tail7 LABEL BYTE
DB 1,0,1,0,0,240,0,0
ALIGN 4
iq2_unwind_nt2_tail8 LABEL BYTE
DB 1,0,0,0
.xdata ENDS
.pdata SEGMENT READONLY ALIGN(4)
ALIGN 4
DD IMAGEREL phase1a_iq2_dot_nt1 + 0
DD IMAGEREL phase1a_iq2_dot_nt1 + 855
DD IMAGEREL iq2_unwind_nt1_body
ALIGN 4
DD IMAGEREL phase1a_iq2_dot_nt1 + 855
DD IMAGEREL phase1a_iq2_dot_nt1 + 856
DD IMAGEREL iq2_unwind_nt1_tail0
ALIGN 4
DD IMAGEREL phase1a_iq2_dot_nt1 + 856
DD IMAGEREL phase1a_iq2_dot_nt1 + 857
DD IMAGEREL iq2_unwind_nt1_tail1
ALIGN 4
DD IMAGEREL phase1a_iq2_dot_nt1 + 857
DD IMAGEREL phase1a_iq2_dot_nt1 + 858
DD IMAGEREL iq2_unwind_nt1_tail2
ALIGN 4
DD IMAGEREL phase1a_iq2_dot_nt1 + 858
DD IMAGEREL phase1a_iq2_dot_nt1 + 859
DD IMAGEREL iq2_unwind_nt1_tail3
ALIGN 4
DD IMAGEREL phase1a_iq2_dot_nt1 + 859
DD IMAGEREL phase1a_iq2_dot_nt1 + 861
DD IMAGEREL iq2_unwind_nt1_tail4
ALIGN 4
DD IMAGEREL phase1a_iq2_dot_nt1 + 861
DD IMAGEREL phase1a_iq2_dot_nt1 + 863
DD IMAGEREL iq2_unwind_nt1_tail5
ALIGN 4
DD IMAGEREL phase1a_iq2_dot_nt1 + 863
DD IMAGEREL phase1a_iq2_dot_nt1 + 865
DD IMAGEREL iq2_unwind_nt1_tail6
ALIGN 4
DD IMAGEREL phase1a_iq2_dot_nt1 + 865
DD IMAGEREL phase1a_iq2_dot_nt1 + 867
DD IMAGEREL iq2_unwind_nt1_tail7
ALIGN 4
DD IMAGEREL phase1a_iq2_dot_nt1 + 867
DD IMAGEREL phase1a_iq2_dot_nt1 + 871
DD IMAGEREL iq2_unwind_nt1_tail8
ALIGN 4
DD IMAGEREL phase1a_iq2_dot_nt2 + 0
DD IMAGEREL phase1a_iq2_dot_nt2 + 1058
DD IMAGEREL iq2_unwind_nt2_body
ALIGN 4
DD IMAGEREL phase1a_iq2_dot_nt2 + 1058
DD IMAGEREL phase1a_iq2_dot_nt2 + 1059
DD IMAGEREL iq2_unwind_nt2_tail0
ALIGN 4
DD IMAGEREL phase1a_iq2_dot_nt2 + 1059
DD IMAGEREL phase1a_iq2_dot_nt2 + 1060
DD IMAGEREL iq2_unwind_nt2_tail1
ALIGN 4
DD IMAGEREL phase1a_iq2_dot_nt2 + 1060
DD IMAGEREL phase1a_iq2_dot_nt2 + 1061
DD IMAGEREL iq2_unwind_nt2_tail2
ALIGN 4
DD IMAGEREL phase1a_iq2_dot_nt2 + 1061
DD IMAGEREL phase1a_iq2_dot_nt2 + 1062
DD IMAGEREL iq2_unwind_nt2_tail3
ALIGN 4
DD IMAGEREL phase1a_iq2_dot_nt2 + 1062
DD IMAGEREL phase1a_iq2_dot_nt2 + 1064
DD IMAGEREL iq2_unwind_nt2_tail4
ALIGN 4
DD IMAGEREL phase1a_iq2_dot_nt2 + 1064
DD IMAGEREL phase1a_iq2_dot_nt2 + 1066
DD IMAGEREL iq2_unwind_nt2_tail5
ALIGN 4
DD IMAGEREL phase1a_iq2_dot_nt2 + 1066
DD IMAGEREL phase1a_iq2_dot_nt2 + 1068
DD IMAGEREL iq2_unwind_nt2_tail6
ALIGN 4
DD IMAGEREL phase1a_iq2_dot_nt2 + 1068
DD IMAGEREL phase1a_iq2_dot_nt2 + 1070
DD IMAGEREL iq2_unwind_nt2_tail7
ALIGN 4
DD IMAGEREL phase1a_iq2_dot_nt2 + 1070
DD IMAGEREL phase1a_iq2_dot_nt2 + 1074
DD IMAGEREL iq2_unwind_nt2_tail8
.pdata ENDS
END
