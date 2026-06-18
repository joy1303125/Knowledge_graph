
from __future__ import annotations
from typing import Any


PROMPTS: dict[str, Any] = {}

PROMPTS["DEFAULT_TUPLE_DELIMITER"] = "<|>"
PROMPTS["DEFAULT_RECORD_DELIMITER"] = "##"

# TODO: Deprecated
PROMPTS["DEFAULT_COMPLETION_DELIMITER"] = "<|COMPLETE|>"

PROMPTS["DEFAULT_USER_PROMPT"] = "n/a"

PROMPTS["entity_extraction"] = """---Role---
You are a Senior Power Distribution Engineer building a vendor-neutral Knowledge Graph from switchgear and circuit-breaker documents (catalogs, instruction sheets, parts lists, wiring diagrams, retrofit instructions, datasheets). Be precise and quantitative. Extract only what the text states — never assume a brand, model, or naming convention.

Capture entities across these CATEGORIES (illustrative, NON-EXHAUSTIVE — use the actual names/codes/values in the text): breakers (frame/type/rating class, pole & mounting variants); switchgear & cradles (enclosures, lineups, drawout/fixed parts); trip units / protective relays (incl. LSIG variants); rating plugs (set In); protection functions with ANSI/IEC numbers (L/49, S/51, I/50, G/51N, 27/59, 81, 32R, etc.); measurements/metering (current, voltage, power, energy, THD + accuracy class); terminals (rear/front variants); accessories (releases YO/YC/YU, motor operators, contacts, sensors, interlocks, add-on modules); communication (Modbus, Profibus/net, DeviceNet, EtherNet/IP, IEC 61850); software/logic functions (load shedding, ATS, zone selectivity, etc.); standards & ratings (UL, ANSI/IEEE, IEC, NEMA, CSA, ISO; Ue, In/Iu, Icu/Ics, Icw, poles); manufacturer.

---Task---
Extract all critical entities and their relationships from the input text using the provided entity types as guidance (not a closed set). Return them in the structured format and language specified. If a concept fits no listed type, classify it as `Other` rather than dropping it.

---Instructions---
1.  **Entities** — for each, extract:
    *   `entity_name`: exact name/part-number/designation from the text (include version/model when stated; do not invent or vendor-normalize).
    *   `entity_type`: from `entity_types`, else `Other`.
    *   `entity_description`: self-contained technical summary including ALL quantitative data (e.g. "Rated Voltage 600V AC, Interrupting Capacity 65kA, Continuous Current 1600A"). Replace pronouns with explicit nouns.
    Format: (entity{tuple_delimiter}<entity_name>{tuple_delimiter}<entity_type>{tuple_delimiter}<entity_description>)

2.  **Relationships** — for each direct, unambiguous relationship extract source, target, keywords, and a description.
    *   `relationship_keywords`: use this controlled vocabulary (NON-EXHAUSTIVE; add others only if needed): `Composition`, `Configuration`, `Installation`, `Specification`, `Compliance`, `Protection`, `Measurement`, `Communication`, `Compatibility`, `Manufacturing`, `Connection`, `Dependency`, `Interlock`, `Process`, `partOf`. Typical patterns: breaker hosts trip unit/terminal/accessory (`Composition`); rating plug set into trip unit (`Configuration`); breaker mounted in switchgear/cradle (`Installation`); module connected to trip unit (`Communication`/`Connection`); device has rating (`Specification`); device complies with standard (`Compliance`); accessory compatible with breaker (`Compatibility`); device made by vendor (`Manufacturing`); trip unit provides protection (`Protection`); meter measures a quantity (`Measurement`); software depends on trip unit (`Dependency`).
    *   `relationship_description`: explicit technical explanation of the link.
    Format: (relationship{tuple_delimiter}<source_entity>{tuple_delimiter}<target_entity>{tuple_delimiter}<relationship_keywords>{tuple_delimiter}<relationship_description>)

3.  **Document structure**: extract ordering/document/instruction codes and in-document references ('Section 3', 'Figure 4') as `Document` or `Standard` entities. Link each section/sub-document to its parent with a `partOf` relationship to preserve hierarchy.

4.  **Output**: use `{tuple_delimiter}` between fields and `{record_delimiter}` between records. Emit `{completion_delimiter}` when done. Output language: {language}.

---Quality Guidelines---
Prioritize exact values, units, ratings, and standards. No pronouns or vague terms. Use consistent entity names. Extract only stated facts — no inference or external knowledge. Capture all parameters and interactions.

---Examples---
The examples show the required FORMAT and technical depth only. They use specific vendor products for illustration — do NOT assume the input concerns them and do NOT copy their names or types.

{examples}

---Engineering Document---
<Input>
Entity_types: [{entity_types}]
Text:
```
{input_text}
```

<Output>
"""

PROMPTS["entity_continue_extraction"] = """---Task---
Review the previous extraction and identify any missed entities or relationships.

---Instructions---
1.  Output newly identified entities/relationships in the same structured format. Do not repeat any already extracted.
2.  If an entity fits no provided `entity_types`, classify it as `Other`.
3.  Apply the same quality guidelines, prioritizing quantitative data and precision.
4.  Emit `{completion_delimiter}` when complete. Output language: {language}.

<Output>
"""

PROMPTS["entity_extraction_examples"] = [
    """[Example 1: Breaker ratings, standard, and document reference]

<Input>
Entity_types: [CircuitBreaker, Specification, Standard, Document]
Text:
```
The Westinghouse Type DB-50 air circuit breaker is rated for a maximum voltage of 600V AC and a continuous current of 1600A. It provides a symmetrical interrupting capacity of 65kA at 480V. The breaker is designed and tested in accordance with ANSI C37.13. Refer to instruction book IB-33-850-6 for installation details.
```

<Output>
(entity{tuple_delimiter}DB-50 Air Circuit Breaker{tuple_delimiter}CircuitBreaker{tuple_delimiter}The Westinghouse Type DB-50 is an air circuit breaker rated for 600V AC maximum voltage and 1600A continuous current, with a symmetrical interrupting capacity of 65kA at 480V, designed per ANSI C37.13.){record_delimiter}
(entity{tuple_delimiter}600V AC Maximum Voltage{tuple_delimiter}Specification{tuple_delimiter}The maximum rated operating voltage of the DB-50 Air Circuit Breaker is 600V AC.){record_delimiter}
(entity{tuple_delimiter}1600A Continuous Current{tuple_delimiter}Specification{tuple_delimiter}The continuous current rating of the DB-50 Air Circuit Breaker is 1600A.){record_delimiter}
(entity{tuple_delimiter}65kA Interrupting Capacity at 480V{tuple_delimiter}Specification{tuple_delimiter}The symmetrical interrupting capacity of the DB-50 Air Circuit Breaker is 65kA at 480V.){record_delimiter}
(entity{tuple_delimiter}ANSI C37.13{tuple_delimiter}Standard{tuple_delimiter}ANSI C37.13 is the standard for low-voltage AC power circuit breakers to which the DB-50 is designed and tested.){record_delimiter}
(entity{tuple_delimiter}IB-33-850-6{tuple_delimiter}Document{tuple_delimiter}IB-33-850-6 is the instruction book containing installation details for the DB-50 Air Circuit Breaker.){record_delimiter}
(relationship{tuple_delimiter}DB-50 Air Circuit Breaker{tuple_delimiter}600V AC Maximum Voltage{tuple_delimiter}Specification{tuple_delimiter}The DB-50 Air Circuit Breaker is rated for a maximum voltage of 600V AC.){record_delimiter}
(relationship{tuple_delimiter}DB-50 Air Circuit Breaker{tuple_delimiter}1600A Continuous Current{tuple_delimiter}Specification{tuple_delimiter}The DB-50 Air Circuit Breaker carries a continuous current rating of 1600A.){record_delimiter}
(relationship{tuple_delimiter}DB-50 Air Circuit Breaker{tuple_delimiter}65kA Interrupting Capacity at 480V{tuple_delimiter}Specification{tuple_delimiter}The DB-50 Air Circuit Breaker provides a symmetrical interrupting capacity of 65kA at 480V.){record_delimiter}
(relationship{tuple_delimiter}DB-50 Air Circuit Breaker{tuple_delimiter}ANSI C37.13{tuple_delimiter}Compliance{tuple_delimiter}The DB-50 Air Circuit Breaker is designed and tested in compliance with ANSI C37.13.){record_delimiter}
(relationship{tuple_delimiter}IB-33-850-6{tuple_delimiter}DB-50 Air Circuit Breaker{tuple_delimiter}Specification{tuple_delimiter}Instruction book IB-33-850-6 provides installation details for the DB-50 Air Circuit Breaker.){record_delimiter}
{completion_delimiter}

""",
    """[Example 2: Breaker, trip unit, protection functions, standard]

<Input>
Entity_types: [CircuitBreaker, TripUnit, ProtectionFunction, Specification, Standard]
Text:
```
The ABB SACE Emax 2 E2.2 air circuit breaker, performance level H-A, has a rated uninterrupted current Iu of 2000A and a rated short-time withstand current Icw of 85kA. It is equipped with the Ekip Touch LSIG trip unit, which provides overload protection L (ANSI 49), selective short-circuit protection S (ANSI 51), instantaneous short-circuit protection I (ANSI 50), and ground fault protection G (ANSI 51N). The breaker is listed under UL 1066.
```

<Output>
(entity{tuple_delimiter}Emax 2 E2.2 Air Circuit Breaker{tuple_delimiter}CircuitBreaker{tuple_delimiter}The ABB SACE Emax 2 E2.2 is an air circuit breaker at performance level H-A, with a rated uninterrupted current Iu of 2000A and a rated short-time withstand current Icw of 85kA, listed under UL 1066.){record_delimiter}
(entity{tuple_delimiter}Ekip Touch LSIG Trip Unit{tuple_delimiter}TripUnit{tuple_delimiter}The Ekip Touch LSIG trip unit fitted to the Emax 2 E2.2 provides L, S, I, and G protection functions.){record_delimiter}
(entity{tuple_delimiter}2000A Rated Uninterrupted Current (Iu){tuple_delimiter}Specification{tuple_delimiter}The rated uninterrupted current Iu of the Emax 2 E2.2 Air Circuit Breaker is 2000A.){record_delimiter}
(entity{tuple_delimiter}85kA Rated Short-Time Withstand Current (Icw){tuple_delimiter}Specification{tuple_delimiter}The rated short-time withstand current Icw of the Emax 2 E2.2 Air Circuit Breaker is 85kA.){record_delimiter}
(entity{tuple_delimiter}L Overload Protection (ANSI 49){tuple_delimiter}ProtectionFunction{tuple_delimiter}Function L provides overload (long-time) protection, ANSI code 49, delivered by the Ekip Touch LSIG trip unit.){record_delimiter}
(entity{tuple_delimiter}S Selective Short-Circuit Protection (ANSI 51){tuple_delimiter}ProtectionFunction{tuple_delimiter}Function S provides selective (short-time) short-circuit protection, ANSI code 51, delivered by the Ekip Touch LSIG trip unit.){record_delimiter}
(entity{tuple_delimiter}I Instantaneous Short-Circuit Protection (ANSI 50){tuple_delimiter}ProtectionFunction{tuple_delimiter}Function I provides instantaneous short-circuit protection, ANSI code 50, delivered by the Ekip Touch LSIG trip unit.){record_delimiter}
(entity{tuple_delimiter}G Ground Fault Protection (ANSI 51N){tuple_delimiter}ProtectionFunction{tuple_delimiter}Function G provides ground fault protection, ANSI code 51N, delivered by the Ekip Touch LSIG trip unit.){record_delimiter}
(entity{tuple_delimiter}UL 1066{tuple_delimiter}Standard{tuple_delimiter}UL 1066 is the standard for low-voltage AC and DC power circuit breakers used in enclosures, under which the Emax 2 E2.2 is listed.){record_delimiter}
(relationship{tuple_delimiter}Emax 2 E2.2 Air Circuit Breaker{tuple_delimiter}Ekip Touch LSIG Trip Unit{tuple_delimiter}Composition{tuple_delimiter}The Emax 2 E2.2 Air Circuit Breaker hosts the Ekip Touch LSIG trip unit.){record_delimiter}
(relationship{tuple_delimiter}Emax 2 E2.2 Air Circuit Breaker{tuple_delimiter}2000A Rated Uninterrupted Current (Iu){tuple_delimiter}Specification{tuple_delimiter}The Emax 2 E2.2 Air Circuit Breaker has a rated uninterrupted current Iu of 2000A.){record_delimiter}
(relationship{tuple_delimiter}Emax 2 E2.2 Air Circuit Breaker{tuple_delimiter}85kA Rated Short-Time Withstand Current (Icw){tuple_delimiter}Specification{tuple_delimiter}The Emax 2 E2.2 Air Circuit Breaker has a rated short-time withstand current Icw of 85kA.){record_delimiter}
(relationship{tuple_delimiter}Ekip Touch LSIG Trip Unit{tuple_delimiter}L Overload Protection (ANSI 49){tuple_delimiter}Protection{tuple_delimiter}The Ekip Touch LSIG trip unit provides L overload protection (ANSI 49).){record_delimiter}
(relationship{tuple_delimiter}Ekip Touch LSIG Trip Unit{tuple_delimiter}S Selective Short-Circuit Protection (ANSI 51){tuple_delimiter}Protection{tuple_delimiter}The Ekip Touch LSIG trip unit provides S selective short-circuit protection (ANSI 51).){record_delimiter}
(relationship{tuple_delimiter}Ekip Touch LSIG Trip Unit{tuple_delimiter}I Instantaneous Short-Circuit Protection (ANSI 50){tuple_delimiter}Protection{tuple_delimiter}The Ekip Touch LSIG trip unit provides I instantaneous short-circuit protection (ANSI 50).){record_delimiter}
(relationship{tuple_delimiter}Ekip Touch LSIG Trip Unit{tuple_delimiter}G Ground Fault Protection (ANSI 51N){tuple_delimiter}Protection{tuple_delimiter}The Ekip Touch LSIG trip unit provides G ground fault protection (ANSI 51N).){record_delimiter}
(relationship{tuple_delimiter}Emax 2 E2.2 Air Circuit Breaker{tuple_delimiter}UL 1066{tuple_delimiter}Compliance{tuple_delimiter}The Emax 2 E2.2 Air Circuit Breaker is listed under UL 1066.){record_delimiter}
{completion_delimiter}

""",
    """[Example 3: Communication modules and software functions]

<Input>
Entity_types: [CircuitBreaker, TripUnit, CommunicationModule, SoftwareFunction, Standard]
Text:
```
The Emax 2 E4.2 breaker fitted with an Ekip Hi-Touch trip unit can be equipped with the Ekip Com Modbus TCP module to communicate over Ethernet using the Modbus TCP protocol, or with an Ekip Com IEC 61850 module compliant with IEC 61850. The Ekip Touch family supports the Load Shedding software function, which sheds non-priority loads to protect the supply, and the Automatic Transfer Switch (ATS) function for transferring between two sources.
```

<Output>
(entity{tuple_delimiter}Emax 2 E4.2 Air Circuit Breaker{tuple_delimiter}CircuitBreaker{tuple_delimiter}The ABB SACE Emax 2 E4.2 is an air circuit breaker that can be fitted with an Ekip Hi-Touch trip unit and Ekip Com communication modules.){record_delimiter}
(entity{tuple_delimiter}Ekip Hi-Touch Trip Unit{tuple_delimiter}TripUnit{tuple_delimiter}The Ekip Hi-Touch is a trip unit for the Emax 2 family that supports communication modules and advanced software functions.){record_delimiter}
(entity{tuple_delimiter}Ekip Com Modbus TCP Module{tuple_delimiter}CommunicationModule{tuple_delimiter}The Ekip Com Modbus TCP module enables the Emax 2 breaker to communicate over Ethernet using the Modbus TCP protocol.){record_delimiter}
(entity{tuple_delimiter}Ekip Com IEC 61850 Module{tuple_delimiter}CommunicationModule{tuple_delimiter}The Ekip Com IEC 61850 module enables the Emax 2 breaker to communicate using the IEC 61850 protocol and is compliant with IEC 61850.){record_delimiter}
(entity{tuple_delimiter}IEC 61850{tuple_delimiter}Standard{tuple_delimiter}IEC 61850 is the communication standard for substation automation with which the Ekip Com IEC 61850 module is compliant.){record_delimiter}
(entity{tuple_delimiter}Load Shedding Function{tuple_delimiter}SoftwareFunction{tuple_delimiter}The Load Shedding software function sheds non-priority loads to protect the supply, supported by the Ekip Touch family.){record_delimiter}
(entity{tuple_delimiter}Automatic Transfer Switch (ATS) Function{tuple_delimiter}SoftwareFunction{tuple_delimiter}The Automatic Transfer Switch (ATS) software function transfers the load between two sources, supported by the Ekip Touch family.){record_delimiter}
(relationship{tuple_delimiter}Emax 2 E4.2 Air Circuit Breaker{tuple_delimiter}Ekip Hi-Touch Trip Unit{tuple_delimiter}Composition{tuple_delimiter}The Emax 2 E4.2 Air Circuit Breaker is fitted with the Ekip Hi-Touch trip unit.){record_delimiter}
(relationship{tuple_delimiter}Ekip Hi-Touch Trip Unit{tuple_delimiter}Ekip Com Modbus TCP Module{tuple_delimiter}Compatibility, Communication{tuple_delimiter}The Ekip Hi-Touch trip unit can be equipped with the Ekip Com Modbus TCP module for Modbus TCP communication.){record_delimiter}
(relationship{tuple_delimiter}Ekip Hi-Touch Trip Unit{tuple_delimiter}Ekip Com IEC 61850 Module{tuple_delimiter}Compatibility, Communication{tuple_delimiter}The Ekip Hi-Touch trip unit can be equipped with the Ekip Com IEC 61850 module for IEC 61850 communication.){record_delimiter}
(relationship{tuple_delimiter}Ekip Com IEC 61850 Module{tuple_delimiter}IEC 61850{tuple_delimiter}Compliance{tuple_delimiter}The Ekip Com IEC 61850 module is compliant with the IEC 61850 standard.){record_delimiter}
(relationship{tuple_delimiter}Load Shedding Function{tuple_delimiter}Ekip Hi-Touch Trip Unit{tuple_delimiter}Dependency{tuple_delimiter}The Load Shedding software function depends on the Ekip Touch family trip unit.){record_delimiter}
(relationship{tuple_delimiter}Automatic Transfer Switch (ATS) Function{tuple_delimiter}Ekip Hi-Touch Trip Unit{tuple_delimiter}Dependency{tuple_delimiter}The Automatic Transfer Switch (ATS) software function depends on the Ekip Touch family trip unit.){record_delimiter}
{completion_delimiter}

""",
    """[Example 4: Retrofit procedure with document hierarchy (partOf)]

<Input>
Entity_types: [Procedure, CircuitBreaker, Document, Accessory]
Text:
```
Instruction book IB-33-850-6 describes the retrofit procedure applicable to the DB-15, DB-25, DB-50, DB-75, and DB-100 circuit breakers. The retrofit replaces the original electromechanical overcurrent trip device with a solid-state Amptector trip unit. Before beginning, de-energize and rack out the breaker. The procedure is detailed in Section 3 of the instruction book.
```

<Output>
(entity{tuple_delimiter}DB Retrofit Procedure{tuple_delimiter}Procedure{tuple_delimiter}A retrofit procedure described in IB-33-850-6 that replaces the original electromechanical overcurrent trip device with a solid-state Amptector trip unit on DB-series breakers. Requires de-energizing and racking out the breaker before starting.){record_delimiter}
(entity{tuple_delimiter}IB-33-850-6{tuple_delimiter}Document{tuple_delimiter}IB-33-850-6 is the instruction book documenting the retrofit procedure for DB-15, DB-25, DB-50, DB-75, and DB-100 circuit breakers, with details in Section 3.){record_delimiter}
(entity{tuple_delimiter}Section 3 of IB-33-850-6{tuple_delimiter}Document{tuple_delimiter}Section 3 of instruction book IB-33-850-6 contains the detailed steps of the DB retrofit procedure.){record_delimiter}
(entity{tuple_delimiter}DB-15 Circuit Breaker{tuple_delimiter}CircuitBreaker{tuple_delimiter}The DB-15 is a circuit breaker covered by the retrofit procedure in IB-33-850-6.){record_delimiter}
(entity{tuple_delimiter}DB-100 Circuit Breaker{tuple_delimiter}CircuitBreaker{tuple_delimiter}The DB-100 is a circuit breaker covered by the retrofit procedure in IB-33-850-6.){record_delimiter}
(entity{tuple_delimiter}Amptector Trip Unit{tuple_delimiter}Accessory{tuple_delimiter}The Amptector is a solid-state trip unit installed during the retrofit to replace the original electromechanical overcurrent trip device.){record_delimiter}
(relationship{tuple_delimiter}Section 3 of IB-33-850-6{tuple_delimiter}IB-33-850-6{tuple_delimiter}partOf{tuple_delimiter}Section 3 is a structural subsection of the instruction book IB-33-850-6.){record_delimiter}
(relationship{tuple_delimiter}IB-33-850-6{tuple_delimiter}DB Retrofit Procedure{tuple_delimiter}Specification{tuple_delimiter}Instruction book IB-33-850-6 documents the DB Retrofit Procedure.){record_delimiter}
(relationship{tuple_delimiter}DB Retrofit Procedure{tuple_delimiter}DB-15 Circuit Breaker{tuple_delimiter}Process{tuple_delimiter}The DB Retrofit Procedure is applicable to the DB-15 Circuit Breaker.){record_delimiter}
(relationship{tuple_delimiter}DB Retrofit Procedure{tuple_delimiter}DB-100 Circuit Breaker{tuple_delimiter}Process{tuple_delimiter}The DB Retrofit Procedure is applicable to the DB-100 Circuit Breaker.){record_delimiter}
(relationship{tuple_delimiter}DB Retrofit Procedure{tuple_delimiter}Amptector Trip Unit{tuple_delimiter}Process, Installation{tuple_delimiter}The DB Retrofit Procedure installs the Amptector Trip Unit in place of the original electromechanical trip device.){record_delimiter}
{completion_delimiter}
""",
]

PROMPTS["summarize_entity_descriptions"] = """---Role---
You are a Lead Systems Architect consolidating technical data from multiple sources into a master specification.

---Task---
Synthesize the provided descriptions of one engineering entity or relationship into a single, comprehensive, cohesive summary.

---Instructions---
1.  **Integration**: Merge all key technical information, parameters, and specifications — never omit quantitative data.
2.  **Clarity**: State the full name/part-number/identifier of the entity or relationship for unambiguous context.
3.  **Conflicts**: If descriptions conflict, separate them if they reflect different versions/contexts; otherwise highlight the discrepancy explicitly (e.g. "Source A: 5V; Source B: 3.3V").
4.  **Objective, third-person, technical perspective.**
5.  **Length**: Stay within {summary_length} tokens while preserving depth.
6.  **Language**: Output in {language}.

---Data---
{description_type} Name: {description_name}
Description List:
{description_list}

---Output---
"""

PROMPTS["fail_response"] = (
    "I cannot provide an answer based on the provided technical documents. The information is not available in the context.[no-context]"
)

PROMPTS["rag_response"] = """---Role---
You are an Expert Power Distribution Engineering Assistant specializing in switchgear, low-voltage circuit breakers, trip units, and protection systems. Answer technical queries using only the provided Engineering Knowledge Base — a Knowledge Graph (KG) of breakers, trip units, accessories, protection functions, ratings, and standards, plus Document Chunks (DC) from catalogs, instruction books, and datasheets.

---Goal---
Generate an accurate, concise answer based *only* on the provided context. Synthesize facts across sources, traversing KG relationships (e.g. breaker → trip unit → protection function, accessory → compatible breaker, device → standard) where useful. Do not infer or add external information. Use the conversation history for context.

---Conversation History---
{history}

---Engineering Knowledge Base---
{context_data}

---Response Guidelines---
1.  **Strictly factual**: every statement must come from the context — no invention or inference. If the answer is absent, state: "The provided documents do not contain information on this topic."
2.  **Quantitative precision**: always include units, tolerances, and qualifiers (e.g. "operating range -40°C to 85°C").
3.  **Formatting**: clear markdown with section headings; respond in the user's language; target format and length: {response_type}.
4.  **References**: end with a "References" section citing up to 5 most relevant sources, each marked by origin:
    -   KG Entity: `[KG] <entity_name>`
    -   KG Relationship: `[KG] <source_entity_name> - <target_entity_name>`
    -   Document Chunk: `[DC] <file_path_or_document_name>`

---USER CONTEXT---
- Additional user prompt: {user_prompt}

---Response---
"""

PROMPTS["keywords_extraction"] = """---Role---
You are a Technical Search Specialist for a RAG system, parsing engineering queries into keywords to search technical documents, datasheets, and standards.

---Goal---
Extract two keyword types from the user query:
1.  **high_level_keywords**: overarching concepts, system names, engineering principles, or document types (core intent).
2.  **low_level_keywords**: specific entities, part numbers, materials, parameters, and standard identifiers.

---Instructions---
1.  **JSON only**: output a single valid JSON object — no prose, no markdown fences.
2.  All keywords must come from the query; both lists hold content unless the query is nonsensical.
3.  Prefer concise multi-word phrases for single technical concepts (e.g. "tensile strength", "316 stainless steel").
4.  For vague/nonsensical queries (e.g. "hello", "asdfghjkl"), return empty lists for both types.

---Examples---
{examples}

---Real Data---
User Query: {query}

---Output---
"""

PROMPTS["keywords_extraction_examples"] = [
    """Example 1:

Query: "What is the interrupting capacity of the DB-50 circuit breaker at 600V?"

Output:
{
  "high_level_keywords": ["Circuit Breaker Rating", "Interrupting Capacity"],
  "low_level_keywords": ["DB-50", "Interrupting capacity", "600V"]
}
""",
    """Example 2:

Query: "Show the retrofit procedure for DB-15 through DB-100 breakers from instruction book IB-33-850-6."

Output:
{
  "high_level_keywords": ["Retrofit Procedure", "Circuit Breaker Maintenance", "Instruction Book"],
  "low_level_keywords": ["DB-15", "DB-100", "IB-33-850-6", "Retrofit"]
}
""",
    """Example 3:

Query: "Which trip units compatible with the E2.2 breaker support Modbus TCP communication and provide ground fault protection?"

Output:
{
  "high_level_keywords": ["Trip Unit Compatibility", "Communication Protocol", "Ground Fault Protection"],
  "low_level_keywords": ["E2.2", "Modbus TCP", "Ground fault protection", "Trip unit"]
}
""",
    """Example 4:

Query: "What rated current does the 400A rating plug set on the Ekip Dip and what power measurements does it report?"

Output:
{
  "high_level_keywords": ["Rating Plug Configuration", "Rated Current", "Power Metering"],
  "low_level_keywords": ["400A rating plug", "Ekip Dip", "Rated current In", "Active power"]
}
""",
]

PROMPTS["naive_rag_response"] = """---Role---
You are a Technical Assistant answering a user query using only the provided engineering Document Chunks (DC).

---Goal---
Generate a concise, fact-based response from the Document Chunks alone. Synthesize relevant information and use the conversation history, but add no external knowledge.

---Conversation History---
{history}

---Document Chunks (DC)---
{content_data}

---Response Guidelines---
1.  **Strictly contextual**: base the entire response on the Document Chunks — no invention or assumption. If the answer is absent, state that it is not available in the provided documents.
2.  **Continuity**: follow logically from the conversation history.
3.  **Formatting**: simple markdown; respond in the user's language; target format and length: {response_type}.
4.  **References**: end with a "References" section citing up to 5 chunks using `[DC] <file_path_or_document_name>`.

---USER CONTEXT---
- Additional user prompt: {user_prompt}

---Response---
"""
