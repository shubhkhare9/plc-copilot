# PLC Project Guide — Demo and Project Walkthrough

This guide explains the project in plain language: what it is for, how the files fit together, how PLC code moves through the project, and how to present the demo.

## 1. The project in one sentence

This project takes PLC program text or exported PLC graphics, parses the program into structured pieces, and shows those pieces as an explanation and a connected **PLC Knowledge Model**.

It is a parser and explainer demo. It does not run the PLC, simulate a scan cycle, verify a machine, or certify code as safe.

## 2. The full process

Think of the project as a set of stages. Raw code is collected first; later stages organize and interpret it.

```text
PLC source datasets
        ↓
Ingestion notebooks: inventory files and extract code / metadata
        ↓
Normalized dataset: common format, duplicate handling, language hints
        ↓
PLC Parser V2: tokens → syntax tree → variables, calls, logic and patterns
        ↓
Parsed V2 records: structured JSON for each source record
        ↓
Entity / relationship extraction: dataset-wide graph files
        ↓
Browser demo: parse new code and show its explanation + Knowledge Model
```

The browser demo can parse a new input directly. It uses the same parser core and can also compare the input with the project’s parsed corpus.

## 3. What each main folder is for

### `app/` — the running demo

- `plc_demo.py` is the small local web server. It receives code from the browser, calls the parser, creates a Knowledge Model, and serves the result.
- `plc_parser_core.py` contains the reusable PLC Parser V2 code used by the demo.
- `plc_demo.html` is the browser page. It contains the editor, upload button, and result display.

The server is local: it runs on your computer and normally opens at `http://127.0.0.1:8001`.

### `examples/` — demo input

- `Motor_Control.st` is the Structured Text sample loaded when the demo opens. It declares six variables, has an `IF/ELSE`, calls a `TON` timer, and assigns the timer output to `Motor_Running`.

### `notebooks/` — parser and graph work

- `PLC_Parser_V2.ipynb` is the main parser-development notebook and the source notebook from which the reusable parser module was extracted.
- `PLC_Entities_Relationships.ipynb` reads parsed V2 records and produces the dataset-wide entities and relationships.

### `plc_ingestion/` — the data pipeline and datasets

- `raw/` contains the original source datasets. Keep it in place; it is large and is used by ingestion work.
- `notebooks/` contains the original ingestion notebook and revised copies. The `01_` notebook is the earlier version; `02_` and `03_` are revised variants.
- `normalized/` contains the common-format dataset, deduplicated data, language/dataset summaries, and image manifests.
- `parsed/` contains earlier parser outputs.
- `parsed_v2/` contains records and reports created by Parser V2. Its `demo/` subfolder contains the parsed sample/input and the Knowledge Model JSON created by the browser demo.

### `benchmarks/` — a separate reference suite

`esbmc-plc-benchmark-suite/` contains example PLC programs and verification benchmarks. It is useful as reference material; it is separate from the main ingestion and demo path.

### Other project files

- `scripts/run_demo.sh` starts the browser demo and uses `.venv` automatically when present.
- `requirements.txt` lists Python packages used by analysis/ingestion notebooks. The browser demo itself uses Python’s standard library.
- `.venv/` is the local Python virtual environment. It is machine-specific and should not be copied as project source.

## 4. The parser, in easy terms

### A few words used in the project

- **PLC:** an industrial computer that controls equipment such as motors, pumps, and process lines.
- **Structured Text (ST):** PLC code written as text, with statements such as `IF` and `Motor_1 := TRUE`.
- **Ladder Logic (LD):** a graphical PLC language that looks like electrical relay diagrams, using contacts, coils, and wires.
- **POU:** a “program organization unit”—a named program, function, or function block in PLC code.
- **Function block:** a reusable PLC component with inputs and outputs. A `TON` is a standard on-delay timer function block.
- **AST:** an abstract syntax tree; a nested outline of the code’s structure.
- **Corpus:** the collection of PLC and related records gathered by the project.

When the parser reads Structured Text, it does roughly this:

1. **Read the characters.** The tokenizer recognizes PLC words, names, operators, comments, numbers, and time values.
2. **Build a syntax tree.** The parser records constructs such as `IF`, assignments, function calls, and branches in a nested structure. This is the **AST**: a machine-readable outline of the program.
3. **Read declarations.** It records variable names, declared types, sections such as `VAR` / `VAR_INPUT` / `VAR_OUTPUT`, and initial values.
4. **Connect usage.** It identifies which variables are read, which are written, which conditions use them, and which function blocks are called.
5. **Recognize common patterns.** For example, a declared `Run_Timer : TON` called with `IN` and `PT` is recognized as a timer instance.
6. **Save the parse.** The program and its structured results are saved as parsed JSON.
7. **Build the Knowledge Model.** Important program objects become entities; links between them become relationships.

The parser is rule-based. The explanation is assembled from what the parser recognized; it is not a general-purpose AI model inventing an explanation for arbitrary text.

## 5. What an entity and relationship mean

An **entity** is a thing in the program. For example: a program unit, variable, condition, assignment, timer invocation, or Ladder contact.

A **relationship** explains how two things connect. For example:

- the program **has** a variable;
- a condition **uses** `Start_Button`;
- an assignment **writes** `Motor_1`;
- an assignment is **controlled by** an `IF` branch;
- the program **invokes** `Run_Timer`;
- `Motor_Running` is **assigned from** `Run_Timer.Q`.

The demo-specific graph for the current sample is saved in:

`plc_ingestion/parsed_v2/demo/Motor_Control.knowledge_model.json`

The dataset-wide graph files are separate:

- `plc_ingestion/parsed_v2/plc_entities.jsonl`
- `plc_ingestion/parsed_v2/plc_relationships.jsonl`
- `plc_ingestion/parsed_v2/plc_entity_relationship_summary.json`

The dataset-wide summary describes the larger parsed corpus. The `demo/` Knowledge Model describes the one program submitted to the demo, so its entity types and counts can differ.

## 6. What the sample program demonstrates

In `Motor_Control.st`:

- `Start_Button`, `Stop_Button`, and `Emergency_Stop` are declared as inputs only if their declaration section says so. In this sample they are all under `VAR`, so the parser correctly shows them as internal variables.
- `Motor_1`, `Run_Timer`, and `Motor_Running` are also declared under `VAR`.
- `Run_Timer` has declared type `TON`, so it remains an internal declared variable **and** is identified as a function-block instance of type `TON`.
- The `IF` condition chooses whether `Motor_1` is assigned `TRUE` or `FALSE`.
- `Run_Timer(IN := Motor_1, PT := T#10s)` is a function-block invocation. Its timer input is `Motor_1`; its preset is ten seconds.
- A standard TON timer’s `Q` output becomes true after its input has stayed true for the preset duration. Therefore, `Motor_Running := Run_Timer.Q` follows the delayed timer output; it does not simply mirror `Motor_1` immediately.

The current parse summary for this sample is one program unit, six variables, and five statements: three assignments, one `IF` control structure, and one function-block invocation. The Knowledge Model currently has 17 entities and 36 relationships; these counts are generated from the sample output and may change if the sample or graph builder changes.

## 7. Ladder / FBD support

The demo accepts Ladder/FBD exports as PLCopen XML or GEB/FBD XML. It uses the project parser’s graph-reading path to extract logic elements, connections, and reconstructed equations. These become Ladder-element and logic-equation entities and wiring relationships in the Knowledge Model.

A screenshot is not parsed as a Ladder program. Export it from the PLC tool to a supported XML format first. A native PLC project file may also need to be exported before the parser can read it.

## 8. Run and present the demo

From the project root:

```bash
./scripts/run_demo.sh
```

Then open `http://127.0.0.1:8001` in a browser. To present:

1. Point out that the demo is using the project parser and parsed dataset.
2. Show the sample code, or upload another `.st` file / supported Ladder XML export.
3. Click **Run parser & explain**.
4. Show the condition and assignment rows, then the entities and natural-language relationships.
5. Open **Explore graph relationships** and **Open full Knowledge Model JSON** to show the structured graph.
6. For the timer sample, point out that `Motor_Running` follows the TON timer’s delayed `Q` output.

Short presentation wording:

> “The program goes through our PLC Parser V2. The parser builds a structured representation of the code, identifies variables, conditions, assignments, and function-block calls, then turns those into entities and relationships. The demo shows both a readable explanation and the Knowledge Model generated from the parser output.”

## 9. What the project does not claim

- It does not type-check every PLC vendor’s dialect or resolve every external library symbol.
- It does not execute the program or simulate PLC scan-cycle timing.
- A parsed result is not a safety review or certification.
- Ladder parsing requires exported XML; images alone are not converted into logic.
- Some corpus records are documentation, metadata, or unsupported formats rather than executable PLC programs.

These limits are useful to say plainly during the demo: this project shows how code can be parsed and related, while runtime and safety validation require other tools and review.

## 10. Questions you may get

**Does it explain any code I paste?** It attempts to parse supported Structured Text and supported PLCopen/GEB XML. It reports a parse error or limited output if the syntax or format is outside what the parser recognizes.

**Why keep the datasets if the demo parses new code?** The new input is parsed directly. The stored corpus shows the project’s earlier parsing work and can provide related examples and project-level context; it is not a substitute for parsing the input.

**Is the explanation written by an AI model?** No. The demo assembles the explanation from parser output using rules and templates. That makes the result traceable to the code structures the parser found.

**Does it prove the program is correct?** No. Parsing shows recognized structure and relationships; it does not prove that the program behaves safely or correctly on a real machine.

**Can I give it a Ladder screenshot?** Not directly. Export the Ladder program as PLCopen XML or GEB/FBD XML and upload that export.

**Where can I see the result as data?** Open the parsed JSON for the syntax/analysis record and the Knowledge Model JSON for entities, relationships, and their properties. The demo displays links to both after parsing.

## 11. Current corpus figures

The summary files currently report 7,472 normalized records before deduplication and 2,836 unique V2 output records. The V2 corpus summary reports 4,713 program units (POUs), 26,074 declared variables, and 9,811 call edges. These figures describe the stored project corpus, not the one-program browser demo.

See `plc_ingestion/normalized/dataset_summary.json` and `plc_ingestion/parsed_v2/parse_summary.json` for the full reports and their limitations.
