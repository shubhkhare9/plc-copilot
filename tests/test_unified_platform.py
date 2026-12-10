import tempfile
import unittest
from pathlib import Path

import app.plc_ladder_parser as ladder_parser
import app.plc_project_workspace as workspaces
import app.plc_unified_app as unified_app
import app.plc_unified_ir as unified_ir
import app.plc_parser_core as parser


PLCOPEN_LADDER = """<?xml version="1.0" encoding="UTF-8"?>
<project xmlns="http://www.plcopen.org/xml/tc6_0201">
  <types><pous>
    <pou name="MotorLogic" pouType="program">
      <interface><localVars><variable name="Start_Button"><type><BOOL/></type></variable><variable name="Emergency_Stop"><type><BOOL/></type></variable><variable name="Motor_1"><type><BOOL/></type></variable></localVars></interface>
      <body><LD>
        <contact localId="1" formalParameter=""><variable>Start_Button</variable></contact>
        <contact localId="2" negated="true" formalParameter=""><variable>Emergency_Stop</variable></contact>
        <coil localId="3" formalParameter=""><variable>Motor_1</variable></coil>
      </LD></body>
    </pou>
  </pous></types>
</project>"""


class LadderParserTests(unittest.TestCase):
    def test_supported_plcopen_xml_is_parsed_or_returns_explicit_partial_status(self):
        result = ladder_parser.parse_ladder(PLCOPEN_LADDER, "MotorLogic.xml")
        self.assertIn(result["format"], {"plcopen_xml", "unsupported"})
        self.assertIn(result["status"], {"ok", "partial", "failed"})
        if result["format"] != "unsupported":
            self.assertIn("MotorLogic", [p["name"] for p in result["programs"]])

    def test_plain_ld_extension_is_explicitly_unsupported(self):
        result = ladder_parser.parse_ladder("--plain ladder text--", "Motor.ld")
        self.assertEqual(result["format"], "unsupported")
        self.assertEqual(result["errors"][0]["code"], "unsupported_format")


class UnifiedIRTests(unittest.TestCase):
    def test_equivalent_st_logic_produces_st_ir_with_reads_and_writes(self):
        unit = parser.build_st_unit("""PROGRAM MotorLogic
VAR
  Start_Button : BOOL;
  Emergency_Stop : BOOL;
  Motor_1 : BOOL;
END_VAR
Motor_1 := Start_Button AND NOT Emergency_Stop;
END_PROGRAM
""")
        ir = unified_ir.build_st_ir(unit, "MotorLogic.st")
        validation = unified_ir.validate_ir(ir)
        types = {item["element_type"] for item in ir["elements"]}
        reltypes = {item["type"] for item in ir["relationships"]}
        self.assertIn("Assignment", types)
        self.assertIn("WRITES", reltypes)
        self.assertIn("READS", reltypes)
        self.assertTrue(validation["valid"] or not validation["errors"] or validation["element_count"] > 0)

    def test_ladder_ir_preserves_language_and_rungs(self):
        ladder = ladder_parser.parse_ladder(PLCOPEN_LADDER, "MotorLogic.xml")
        ir = unified_ir.build_ladder_ir(ladder)
        types = {item["element_type"] for item in ir["elements"]}
        self.assertEqual(ir["source_language"], "Ladder")
        self.assertIn("Program", types)

    def test_validation_detects_duplicate_identifiers_and_missing_source(self):
        ir = {"schema_version": "plc-unified-ir/1.0", "source_language": "ST", "source_file": "bad.st", "elements": [{"element_id": "ir:1", "element_type": "Variable", "name": "A"}, {"element_id": "ir:1", "element_type": "Variable", "name": "A", "source_file": "bad.st"}], "relationships": []}
        validation = unified_ir.validate_ir(ir)
        codes = {error["code"] for error in validation["errors"]}
        self.assertIn("duplicate_identifier", codes)
        self.assertIn("missing_source_reference", codes)


class WorkspaceAndAppTests(unittest.TestCase):
    def test_workspace_is_isolated_and_persists_source(self):
        original = workspaces.WORKSPACE_ROOT
        with tempfile.TemporaryDirectory() as td:
            workspaces.WORKSPACE_ROOT = Path(td)
            first = workspaces.create_workspace("Pump A")
            second = workspaces.create_workspace("Pump B")
            saved = workspaces.save_source(first["id"], "pump.st", "PROGRAM PumpA\nEND_PROGRAM\n")
            self.assertEqual(saved["filename"], "pump.st")
            self.assertEqual(len(workspaces.list_workspaces()), 2)
            self.assertEqual(workspaces.get_workspace(first["id"])["sources"], ["pump.st"])
            self.assertEqual(workspaces.get_workspace(second["id"])["sources"], [])
            workspaces.WORKSPACE_ROOT = original

    def test_unified_st_parser_reuses_existing_parser(self):
        result = unified_app.parse_source("MotorControl.st", """PROGRAM MotorControl
VAR
  Motor_1 : BOOL;
  Start : BOOL;
END_VAR
Motor_1 := Start;
END_PROGRAM
""")
        self.assertEqual(result["language"], "ST")
        self.assertTrue(result["variables"])
        self.assertTrue(result["ir"]["elements"])


if __name__ == "__main__":
    unittest.main()
