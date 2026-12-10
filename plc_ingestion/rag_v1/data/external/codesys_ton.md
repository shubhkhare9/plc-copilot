---
title: CODESYS Standard Library — TON (Function Block)
source_url: https://content.helpme-codesys.com/en/libs/Standard/3.5.22.0/Timer/TON.html
source_type: external_documentation
publisher: CODESYS Development GmbH
vendor: CODESYS
plc_family: CODESYS Control
function_block: TON
source_version: Standard Library 3.5.22.0
source_authority: official_vendor_documentation
document_kind: locally_authored_summary
attribution: Summary of the linked CODESYS online documentation; no source manual copied into this repository.
---
# CODESYS Standard Library — TON

This note summarizes the official CODESYS Standard Library TON page. TON is a standard non-retentive on-delay function block. Its `IN` input is BOOL, `PT` is TIME, and `Q` and `ET` are outputs. A rising edge at IN starts the delay counter. While IN remains TRUE, ET reports elapsed time from that rising edge and advances toward PT. Q becomes TRUE when IN is TRUE and the preset delay has elapsed.

When IN changes from TRUE to FALSE, the falling edge resets the delay counter: Q becomes FALSE and ET returns to T#0s, ready for another timing cycle. If IN goes FALSE before PT expires, Q remains FALSE (it never becomes TRUE) and ET resets. If IN goes FALSE after PT expires, Q first becomes TRUE while IN is still TRUE, then becomes FALSE and ET resets on the falling edge. This non-retentive TON behavior is distinct from a retentive TONR timer.

The page's Structured Text example declares `TONInst : TON`, calls `TONInst(IN := VarBOOL1, PT := T#5s)`, and assigns `VarBOOL2 := TONInst.Q`. The linked CODESYS Standard Library 3.5.22.0 page states that a rising edge starts the delay counter and a falling edge resets it. The reset-output description above explains the standard non-retentive TON behavior; the linked page does not describe TONR.
