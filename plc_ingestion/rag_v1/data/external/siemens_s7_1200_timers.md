---
title: SIMATIC S7-1200 Programmable Controller — System Manual, Timer instructions
source_url: https://support.industry.siemens.com/cs/attachments/download/36932465/s71200_system_manual_en-US_en-US.pdf
source_type: external_documentation
publisher: Siemens
vendor: Siemens
plc_family: SIMATIC S7-1200
function_block: TP; TON; TOF; TONR
technical_topic: PLC timer instructions, on-delay, retentive timer
source_version: System Manual, 04/2012, A5E02486680-06
source_authority: official_vendor_manual
document_section: 7.2 Timers
document_kind: locally_authored_summary
attribution: Summary of Siemens document 36932465; official manual remains at the linked Siemens URL and is not redistributed here.
---
# Siemens S7-1200 — Timer instructions

This note summarizes the timer instruction section of the Siemens S7-1200 System Manual (document 36932465, section 7.2, “Timers”, issue 04/2012, A5E02486680-06). It describes TP as a pulse timer, TON as an on-delay timer, TOF as an off-delay timer, and TONR as a retentive on-delay timer. The manual describes TONR as accumulating elapsed time over multiple timing periods until its R input resets it. TONR's retentive behavior must not be confused with standard non-retentive TON behavior; the separate CODESYS TON reference documents that TON resets on a falling edge of IN.

The manual shows the SCL call interface with IN and PT inputs and Q and ET outputs. For a given CPU instruction, Siemens describes timer data as stored in a timer structure and timing as based on the CPU's continuously running internal timer. On a timer start edge, the current internal CPU timer value is copied to the structure's START member. During an update, that start value is subtracted from the current internal timer; the ELAPSED and Q members are updated, and elapsed time is clamped at the preset. The TONR accumulation statement above is based on the manual's timer description; the linked PDF could not be fetched in this environment (HTTP 403). Behavior and implementation details are vendor-specific; consult the manual for the target CPU and firmware.
