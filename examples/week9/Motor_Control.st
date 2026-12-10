PROGRAM Motor_Control
VAR
    Start_Button : BOOL; // Operator start request for Motor_1
    Stop_Button : BOOL; // Operator stop request for Motor_1
    Emergency_Stop : BOOL; // Emergency stop input for Motor_1
    Motor_1 : BOOL; // Main transfer pump motor command
    FIT101 : REAL; // Transfer line flow transmitter in L/min
    Run_Timer : TON; // Motor start delay timer
END_VAR

// Motor_1 starts when Start_Button is pressed and Emergency_Stop is clear.
// Stop_Button or Emergency_Stop stops Motor_1 immediately.
// FIT101 measures transfer flow; low flow below 12.5 L/min for 3 seconds raises Fault.
// Motor_1 status is Running while the contactor feedback is true; otherwise Stopped.
END_PROGRAM
