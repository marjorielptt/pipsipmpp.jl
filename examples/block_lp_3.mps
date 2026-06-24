NAME          blocklp3
OBJSENSE
 MIN
ROWS
 N  cost
 E  balance_1
 E  balance_2
 E  balance_3
 L  cap_con_1
 L  cap_con_2
 L  cap_con_3
 L  budget
COLUMNS
    cap        cost        5.0
    cap        cap_con_1    -1.0
    cap        cap_con_2    -1.0
    cap        cap_con_3    -1.0
    gen_1      cost        2.0
    gen_1      balance_1    1.0
    gen_1      cap_con_1    1.0
    gen_1      budget        1.0
    unmet_1    cost        100.0
    unmet_1    balance_1    1.0
    gen_2      cost        2.0
    gen_2      balance_2    1.0
    gen_2      cap_con_2    1.0
    gen_2      budget        1.0
    unmet_2    cost        100.0
    unmet_2    balance_2    1.0
    gen_3      cost        2.0
    gen_3      balance_3    1.0
    gen_3      cap_con_3    1.0
    gen_3      budget        1.0
    unmet_3    cost        100.0
    unmet_3    balance_3    1.0
RHS
    rhs        balance_1    17.0
    rhs        balance_2    18.0
    rhs        balance_3    19.0
    rhs        budget        43.2
BOUNDS
ENDATA
