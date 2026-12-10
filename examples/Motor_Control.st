PROGRAM Motor_Control
VAR
    Start_Button    : BOOL;
    Stop_Button     : BOOL;
    Emergency_Stop  : BOOL;
    Motor_1         : BOOL := FALSE;
    Run_Timer       : TON;
    Motor_Running   : BOOL;
END_VAR

IF Start_Button AND NOT Emergency_Stop AND NOT Stop_Button THEN
    Motor_1 := TRUE;
ELSE
    Motor_1 := FALSE;
END_IF;

Run_Timer(IN := Motor_1, PT := T#10s);

Motor_Running := Run_Timer.Q;

END_PROGRAM
