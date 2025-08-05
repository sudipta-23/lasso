import argparse
import os
import re
import json
import sys
import shutil
import openai
from collections import defaultdict
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from docx import Document


vacuity_theorems = [
    "Theorem 1: Checking Vacuity Efficiently...",
    "Theorem 2: Time Complexity...",
    "Theorem 3: Complexity of Checking Vacuity in CTL...",
    "Theorem 4: Deciding Whether a Formula is Linearly Witnessable...",
    "Theorem 5: Relationship Between Linearly Witnessable & Linearly Counterable Formulas...",
    "Theorem 6: Relating Satisfaction of Branching Formula to LTL Equivalent...",
    "Theorem 7: Checking Whether a CTL Formula is Linearly Witnessable...",
    "Theorem 8: Using Counterexamples to Find Interesting Witnesses...",
    "Theorem 9: Complexity of Finding an Interesting Witness..."
]
# Defining the nine vacuous rules
vacuous_rules = """  
    (phi) represents the entire formula that we are checking in the system M
    (psi) is a subformula of phi, meaning it is a smaller part of the larger formula.

    Theorem 1: Checking Vacuity Efficiently
    It states that the following are equivalent:
        1. psi does not affect phi in M.
        2. M satisfies phi[psi <- true] iff M satisfies phi[psi <- false].
    If we replace psi with true and false, and the system still satisfies phi, then psi does not contribute to the truth of phi -> meaning phi is satisfied vacuously.


    Theorem 2: Time Complexity
    The problem of checking whether a system M satisfies a formula phi
    vacuously can be solved in time O(CM(|phi|) · |phi|).

    Theorem 3: Complexity of Checking Vacuity in CTL
    For phi in CTL ,a subformula psi of phi with multiple occurrences,
    and a system M,the problem of deciding whether psi does not affect phi in M is
    co-NP-complete.
    Consider a system M and a formula phi such that M |= phi. A path pie of M is an interesting witness for phi in M if pie satisfies phi non-vacuously

    Theorem 4:
    Given a CTL formula phi,deciding whether phi is linearly witnessable
    is in 2EXPTIME and is EXPTIME-hard.
    Determining whether a CTL formula is linearly witnessable:
         Is in 2EXPTIME (double-exponential time complexity).
         Is EXPTIME-hard (meaning it is at least as hard as the hardest problems solvable in exponential time).

    Theorem 5: Relationship Between Linearly Witnessable & Linearly Counterable Formulas
    A branching temporal logic formula phi is linearly counterable if and only if ~phi (the negation of phi) is linearly witnessable.
    What This Means:
         If phi is linearly counterable, then when a system fails to satisfy phi, we can find a single path that shows this failure.
         If ~phi is linearly witnessable, then whenever a system satisfies ~phi, there is a single path that proves this satisfaction.
         Since a formula failing to hold is the same as its negation being satisfied, these two concepts are equivalent.
        
    Theorem 6:
    For a branching temporal logic formula phi and a system M, we have:

    M does not satisfy A phi d <--> M has a path pie such that pie does not satisfy phi
    
    What This Means:
         A phi d is the LTL version of phi after removing branching quantifiers.
         This theorem states that M does not satisfy A phi d if and only if M has a path pie that does not satisfy phi.
         This helps relate the satisfaction of a branching formula phi to its LTL equivalent A phi d.
        
    Theorem 7: Checking Whether a CTL Formula is Linearly Witnessable in a System M
    For a CTL* formula phi and a system M, deciding whether phi is linearly witnessable in M is PSPACE-complete.
    What This Means:
         PSPACE-complete means that:
            The problem can be solved using polynomial space (PSPACE).
            The problem is as hard as the hardest problems in PSPACE (i.e., checking it is computationally difficult).
         This means checking if a formula is linearly witnessable in a system M requires a lot of computational resources.
        
    Theorem 8: Using Counterexamples to Find Interesting Witnesses
    For a formula phi and a system M, a counterexample for ~witness(phi) in M is an interesting witness for phi in M.
    What This Means
         We can find an interesting witness by generating a counterexample for ~witness(phi).
         This is because witness(phi) is designed to ensure that all subformulas of phi contribute meaningfully to its truth.

    Theorem 9: Complexity of Finding an Interesting Witness
    For an LTL or CTL* formula phi and a system M, an interesting witness for phi in M can be generated in polynomial space. However, deciding whether such a witness exists is PSPACE-complete.

    """

def load_design_specs(json_path):
    with open(json_path, 'r') as file:
        return json.load(file)

def validate_args(args):
    # Validate --dir
    if not os.path.isdir(args.dir) or not os.listdir(args.dir):
        print(f"Error: The directory '{args.dir}' is invalid or empty.")
        sys.exit(1)

    # Validate --exedir
    if not os.path.isdir(args.exedir):
        print(f"Error: The execution directory '{args.exedir}' is invalid or empty.")
        sys.exit(1)

    # Validate --config
    if not os.path.isfile(args.config):
        print(f"Error: Config file '{args.config}' does not exist.")
        sys.exit(1)
    else:
        try:
            with open(args.config) as f:
                json.load(f)
        except Exception as e:
            print(f"Error: Config file '{args.config}' is not valid JSON.\n{e}")
            sys.exit(1)

    if args.specs:
        if not os.path.isfile(args.specs):
            print(f"Error: Design Specs file '{args.specs}' does not exist.")
            sys.exit(1)
        else:
            try:
                with open(args.specs) as f:
                    json.load(f)
            except Exception as e:
                print(f"Error: Design Specs file '{args.specs}' is not valid JSON.\n{e}")
                sys.exit(1)

    if args.rag and not args.doc:
        print(f"--doc is required when --rag is specified...exiting..")
        sys.exit(1)



def read_config_json(config_json_file_path):
    with open(config_json_file_path, 'r') as f:
        data = json.load(f)

    # # Extract keys and store in a list variable
    # keys_list = list(data.values())

    # return keys_list
    return data

def load_knowledge_base_from_docx(docx_path, chunk_size=500):
    doc = Document(docx_path)
    full_text = []

    for para in doc.paragraphs:
        text = para.text.strip()
        if text:
            full_text.append(text)

    paragraphs = full_text
    chunks = []
    current_chunk = ""
    for para in paragraphs:
        if len(current_chunk) + len(para) < chunk_size:
            current_chunk += " " + para
        else:
            chunks.append(current_chunk.strip())
            current_chunk = para
    if current_chunk:
        chunks.append(current_chunk.strip())
    return chunks

# Retrieve top-k relevant chunks
def retrieve_relevant_context(query, documents, top_k=3):
    vectorizer = TfidfVectorizer()
    vectors = vectorizer.fit_transform(documents + [query])
    cosine_sim = cosine_similarity(vectors[-1], vectors[:-1])
    top_indices = cosine_sim[0].argsort()[-top_k:][::-1]
    return "\n\n".join([documents[i] for i in top_indices])

# Run RAG query
def rag_query(query, documents):
    context = retrieve_relevant_context(query, documents)

    prompt = f"""You are given hardware specification text.

    Context:
    {context}

    Task:
    Based on this, extract a module-level description with the following information:
    1. Signal name
    2. Port declaration (Input/Output)
    3. Description (Definition, bit width, signal type)
    4. Functionality
    5. Any interconnects with other signals
    6. Additional information required for assertions
    7. Microarchitecture design

    Question: {query}

    Answer:"""

    response = openai.ChatCompletion.create(
        model="gpt-4",
        messages=[{"role": "user", "content": prompt}]
    )
    
    return response['choices'][0]['message']['content']

def shot_learning():
    "Do not use procedural statements (for, if, while) inside properties."
    "Use only boolean expressions, sequences, and implication operators."
    "No for, while, always, initial, or begin-end blocks inside properties."

    "Every property must end with endproperty."

    "Every assert property must match a property name."

def llm_prompt(prompt):
    retries=3
    delay=5
    for attempt in range(retries):
        try:
            response = openai.ChatCompletion.create(
                model="gpt-4",
                messages=[{"role": "system", "content": "You are an expert in Formal Verification and SystemVerilog Assertions, and write all properties in liveliness and safety properties and include fairness and also cover - deadlock, livelock, satarvation scenarios along with deal with state space explosion problems using giving the constraints, symbolic tokens, assumptions..etc also try to use auxullary codes and write efficent properties instead of complex assertions"},
                        {"role": "user", "content": prompt}],
                temperature=0.5
            )
            return response["choices"][0]["message"]["content"]
        except openai.error.APIError as e:
            print(f"[Attempt {attempt+1}] APIError: {e}. Retrying in {delay} seconds...")
            time.sleep(delay)
    
    raise RuntimeError("Failed to reach OpenAI API after multiple retries.")

# Function to generate SVAs based on the module description
def generate_sva(rtl_module,ip_data,rag_response):

    #setting the context
    if ip_data is not None:
        description = ip_data.get("description", "")
        inputs = ", ".join(ip_data.get("inputs", []))
        outputs = ", ".join(ip_data.get("outputs", []))
        opr = ip_data.get("type", "")
        privilege = ip_data.get("privilege_level", "")

        prompt_intro = (
            f"You are analyzing an IP block named '{ip_data['ip_name']}' from SoC"
            f"which implements: {description}. "
            f"It operates as '{opr}' and requires '{privilege}' level.\n"
            f"Inputs: {inputs}\nOutputs: {outputs}\n\n"
        )
        #print(prompt_intro)
        response = llm_prompt(prompt_intro)

    if rag_response is not None:
        response = llm_prompt(rag_response)
        
    prompt = f"""
    9 rules {vacuous_rules}
    Here are the 9 Vacuous Rules you need to memorize and learn for future use based on these 9 theorems and utilize these 9 theorems to generate valid and non-vacuous system Verilog assertions for the Module design.
    
    and also analye the following system verilog assertions syntax all SVA generated should be in this semantic or syntax property zero_out;@(posedge Op) Result == 8'b0;endproperty
    assert property (zero_out);


    Now, analyze the following Verilog module and generate SystemVerilog Assertions (SVAs) based on these rules:

    {rtl_module}

    Can you generate System Verilog Assertions for the Design/Module given below by applying the 9 Vacuous rules?
    """
    print("Vacutity checking...")
    print("Please wait...it may take some time...")
    response = llm_prompt(prompt)
    return response



def extract_module_info(rtl_module):
    """Extracts module name, input and output signal declarations from non-ANSI style RTL."""
    
    # Extract module name
    module_match = re.search(r'module\s+(\w+)\s*\((.*?)\)\s*;', rtl_module, re.DOTALL)
    if not module_match:
        raise ValueError("Module name not found.")
    module_name = module_match.group(1)

    # Extract all input/output declarations (outside port list)
    input_lines = re.findall(r'input\s+(?:\[[^\]]+\]\s*)?[\w\s,]+;', rtl_module)
    output_lines = re.findall(r'output\s+(?:\[[^\]]+\]\s*)?[\w\s,]+;', rtl_module)
    print(f"input_lines: {input_lines}\n")
    print(f"output_lines: {output_lines}\n")
    # Clean up formatting
    input_lines = [line.strip() for line in input_lines]
    output_lines = [line.strip() for line in output_lines]

    print(f"Module Name: {module_name}")
    print("Inputs:")
    for line in input_lines:
        print(f"  {line}")
    print("Outputs:")
    for line in output_lines:
        print(f"  {line}")

    return module_name, input_lines, output_lines

# def generate_testbench(module_name, input_lines, output_lines):
#     """Generates a top-level testbench for a given module using input/output lines."""
#     print("input,output",input_lines,output_lines)
#     tb_name = f"{module_name}_test"

#     # Combine input and output lines
#     all_ports = input_lines + output_lines

#     # Convert each signal declaration to 'logic' and split individual signal names
#     port_declarations = []
#     port_names = []

#     for line in all_ports:
#         # Replace input/output with logic
#         logic_line = re.sub(r'\b(input|output)\b', 'logic', line).rstrip(';')

#         # Separate bit-width (if any) from the signal names
#         match = re.match(r'logic\s*(\[[^\]]+\])?\s*(.+)', logic_line)
#         if match:
#             width = match.group(1) or ''
#             signals = match.group(2).split(',')
#             for sig in signals:
#                 sig_name = sig.strip()
#                 port_declarations.append(f"    logic {width} {sig_name},".strip())
#                 port_names.append(sig_name)

#     # Add a clock if not present
#     if not any("clk" in name.lower() for name in port_names):
#         port_declarations.append("    logic clk")
#         #port_names.append("clk")

#     # Build DUT instantiation
#     port_map = ",\n        ".join([f".{name}({name})" for name in port_names])
#     dut_instantiation = f"    {module_name} uut (\n        {port_map}\n    );"

#     #dut_instantiation = f"    {module_name} uut (.*);"
#     # Generate full testbench code
#     testbench_code = f"""
#     module {tb_name}(

#         // Testbench signals
#     {chr(10).join(port_declarations)}
#     );
#         // DUT instantiation
#     {dut_instantiation}

#     """
#     return testbench_code, tb_name

def extract_assertions(response_text):
    #print("response_text   _---", response_text)

    # Regex pattern to match both `property ... endproperty` blocks and direct `assert property (...)`
    sva_pattern = r'''
        (                           # Capture group for property-based assertions
            property\s+\w+\s*;      # Match 'property <name>;'
            .*?                     # Match the property body
            endproperty              # Match 'endproperty 
            \s*assert\s+property\s*\(\s*\w+\s*\);  # Match 'assert property (name);'
        )
        |
        (                           # Capture group for property-based assertions
            property\s+\w+\s*;      # Match 'property <name>;'
            .*?                     # Match the property body
            endproperty              # Match 'endproperty'
            \s*assert\s+property\s*\(\s*\w+\s*\) # Match 'assert property (name)'
        )
        \s*(?:else\s*\$error\(.*?\))?;  # Optionally match 'else $error(...)' and ignore it
        |
        (                           # Capture group for direct `assert property (...)` statements
            assert\s+property\s*\(  # Match 'assert property ('
            .*?                     # Match the assertion content
            \)                     # Match the closing ')' and semicolon
        )
        \s*(?:else\s*\$error\(.*?\))?;
    '''

    # Extract all matches
    # matches = re.findall(sva_pattern, response_text, re.DOTALL | re.VERBOSE)

    # assertions = [match for group in matches for match in group if match]
    # print("assertions ---", assertions)
    matches = re.findall(sva_pattern, response_text, re.DOTALL | re.VERBOSE)

    assertions = [match.strip()+ (";" if not match.strip().endswith(";") else "") for group in matches for match in group if match.strip()]

    #print("Extracted assertions:", assertions)

    return assertions  # Return the assertions as a list

def validate_assertions(assertions):
    """Validate assertions using vacuity theorems"""
    valid_assertions = []
    #print("assertions -- ",assertions)
    print("Validating assertions...")
    for assertion in assertions:
        #print ("assertion\n",assertion)
        for theorem in vacuity_theorems:
            prompt = f"Does the following assertion satisfy the vacuity theorem?\n\nAssertion:\n{assertion}\n\nTheorem:\n{theorem}\n\nReply with 'Valid' or 'Invalid' and a brief explanation."
            response = llm_prompt(prompt)
            #print ("response\n",response)
            if "Valid" in response:
                valid_assertions.append(assertion)
                #print ("valid_assertion\n",valid_assertions)
                break  # If valid, move to the next assertion

    return valid_assertions

def write_valid_assertions(assertions, rtl_module, module_code, hier_modules, exedir, itr):
    filename = exedir + "/" + str(rtl_module) + "_" + "w_assertions" + "_"+ str(itr) + ".sv"


    end_idx = module_code.rfind('endmodule')
    if end_idx == -1:
        raise ValueError("No 'endmodule' found in the module code.")
        sys.exit(1)

    # Insert SVAs before 'endmodule'
    updated_code = (
        module_code[:end_idx].rstrip() + '\n\n' +
        "\n\n".join(assertions) + '\n\n' +
        module_code[end_idx:]
    )
  
    cleaned_code = rename_duplicate_properties(updated_code)
    with open(filename, "w") as file:
        file.write(cleaned_code)

    return filename

def write_hier_modules(sva_file_name,rtl_module,hier_modules,exedir, itr):
    filename = exedir + "/" + str(rtl_module) + "_" + "w_assertions_hier" + "_"+ str(itr) + ".sv"

    with open(sva_file_name, 'r') as infile:
            content = infile.read()
    with open(filename, "w") as file:
        file.write(content)
        for module_name, module_code in hier_modules.items():
            if module_name != rtl_module:
                # f.write(f"// Module: {module_name}\n")
                file.write("\n")
                file.write(module_code)
                file.write("\n")

    return filename



# TCL script for JasperGold
def generate_jg_tcl_script(module_name, hier_modules, sva_file_name, exedir, clk_name, rst_name, itr):

    filename = exedir + "/" + str(module_name) + "_" + "jg" + "_"+ str(itr) + ".tcl"
    with open(filename, "w") as file:
        file.write("analyze -sv " + str(sva_file_name) + "\n")
        
        # for module in hier_modules:
        #     if module != module_name:
        #         file.write("analyze -sv " + str(module) + ".v\n")
        file.write("elaborate -top " + module_name + "\n")
        file.write("\n")
        file.write("clock " + clk_name + "\n")
        file.write("reset " + rst_name + "\n")
        file.write("get_design_info\n")
        file.write("set_max_trace_length 50\n")
        file.write("set_engine_mode {K I N}\n")
        file.write("prove -all\n")
        file.write("report\n")
        file.write("exit\n")

    print(f"TCL script saved to {filename}")
    return filename

def generate_jg_coverage_script(module_name, hier_modules, sva_file_name, exedir, clk_name, rst_name, itr):
    filename = exedir + "/" + str(module_name) + "_" + "jg_coverage" + "_"+ str(itr) + ".tcl"
    with open(filename, "w") as file:
        file.write("check_cov -init -model all -type all\n")
        file.write("analyze -sv " + str(sva_file_name) + "\n")
        # for module in hier_modules:
        #     if module != module_name:
        #         file.write("analyze -sv " + str(module) + ".v\n")
        file.write("elaborate -top " + module_name + "\n")
        file.write("clock " + clk_name + "\n")
        file.write("reset " + rst_name + "\n")
        file.write("get_design_info\n")
        file.write("check_cov -measure\n")
        file.write("check_cov -report\n")
        file.write("exit\n")

    print(f"TCL script saved to {filename}")
    return filename


def extract_formal_coverage(report_file):
    """Extracts Formal Coverage percentage from the coverage report."""
    with open(report_file, "r") as file:
        text = file.read()

    matches = re.findall(r'\d+\.\d+%\s\(\d+/\d+\)', text)
    
    if matches and len(matches) >= 3:
        print("Formal Coverage: found ")
        return matches[0]
    else:
        print("Formal Coverage not found.")
        return "0.0%"  # Default value

def extract_stimuli_coverage(report_file):
    """Extracts Stimuli Coverage percentage from the coverage report."""
    with open(report_file, "r") as file:
        text = file.read()

    matches = re.findall(r'\d+\.\d+%\s\(\d+/\d+\)', text)
    
    if matches and len(matches) >= 3:
        print("Stimuli Coverage: found ")
        return matches[1]
    else:
        print("Stimuli Coverage not found.")
        return "0.0%"  # Default value

def extract_checker_coverage(report_file):
    """Extracts Checker Coverage percentage from the coverage report."""
    with open(report_file, "r") as file:
        text = file.read()

    matches = re.findall(r'\d+\.\d+%\s\(\d+/\d+\)', text)
    
    if matches and len(matches) >= 3:
        print("Checker Coverage: found ")
        return matches[2]
    else:
        print("Checker Coverage not found.")
        return "0.0%"  # Default value

def run_jaspergold(filename):
    # os.system("source /apps/settings")
    print("Running JasperGold...")
    os.system(f"jg -no_gui {filename} > {filename}.log")
    return None

def run_jg_get_coverage(filename_cov):
    #os.system("source /apps/settings")
    print("Running JasperGold...")
    os.system(f"jg -cov -no_gui {filename_cov} > {filename_cov}.log")
    checker_coverage = "0.0%"
    stimuli_coverage = "0.0%"
    formal_coverage = "0.0%"
    err_flag = 0
    try:
        with open(filename_cov+".log", 'r') as file:
            lines = file.readlines()
        last_lines = lines[-5:]
        errors_found = [line for line in last_lines if "ERROR" in line]

        # If errors are found, print the errors
        if errors_found:
            print("Errors while running JasperGold..check anf fix the issues...")
            err_flag = 1

    except FileNotFoundError:
        print(f"Error: The log file was not found.")
        return False
    except Exception as e:
        print(f"An error occurred while reading the log file: {e}")
        return False

    if err_flag == 0:
        checker_coverage = extract_checker_coverage(f"{filename_cov}.log")
        stimuli_coverage = extract_stimuli_coverage(f"{filename_cov}.log")
        formal_coverage = extract_formal_coverage(f"{filename_cov}.log")
    return checker_coverage, stimuli_coverage, formal_coverage, err_flag

#run jasper script
def run_jasper_and_get_coverage(filename, filename_cov):
    #os.system("source /apps/settings")
    print("Running JasperGold...")
    os.system(f"jg -no_gui {filename} > {filename}.txt")
    print("Executing JasperGold_coverage...")
    os.system(f"jg -cov -no_gui {filename_cov} > {filename_cov}.txt")
    coverage = extract_checker_coverage(f"{filename_cov}.txt")
    return coverage

def append_assertions_to_file(assertions, filename="generated_assertions.sva"):
    with open(filename, "a") as f:  # 'a' mode = append
        f.write("\n\n// New Assertions Appended\n")
        for assertion in assertions:
            f.write(assertion + "\n")
    print(f"? Appended {len(assertions)} new assertions to {filename}")


def extract_verilog_modules(file_path):
    with open(file_path, 'r') as file:
        code = file.read()

    # Regular expression to match entire module blocks
    pattern = r'\bmodule\s+(\w+)\b.*?\bendmodule\b'
    matches = re.finditer(pattern, code, re.DOTALL)

    modules = {}
    for match in matches:
        module_name = match.group(1)
        module_code = match.group(0)
        modules[module_name] = module_code

    return modules


def extract_ip_info(design_data, target_ip_name):
    for ip in design_data.get("ips", []):
        if ip.get("ip_name") == target_ip_name:
            return ip
    return None


def find_instantiated_modules(module_code, all_known_modules):
    instantiated = set()
    
    pattern = re.compile(r'^\s*(\w+)\s+\w+\s*\(', re.MULTILINE)
    matches = pattern.findall(module_code)
    for m in matches:
        if m in all_known_modules:
            instantiated.add(m)
    return instantiated


def get_module_hierarchy(top_module_name, all_modules_flat):
    """
    Given a top module name and all known modules,
    return a dict of all modules needed for the hierarchy.
    """
    needed_modules = {}
    visited = set()

    def dfs(module_name):
        if module_name in visited:
            return
        visited.add(module_name)

        if module_name not in all_modules_flat:
            print(f"Warning: Module '{module_name}' not found in RTL.")
            return

        code = all_modules_flat[module_name]
        needed_modules[module_name] = code
        submodules = find_instantiated_modules(code, all_modules_flat)
        for sub in submodules:
            dfs(sub)

    dfs(top_module_name)
    return needed_modules


def rename_duplicate_properties(verilog_code):
    # Regex to match property declarations and their assertions
    prop_decl_pattern = re.compile(r'\bproperty\s+(\w+)\b')
    assert_pattern = re.compile(r'\bassert\s+property\s*\(\s*(\w+)\s*\)')

    lines = verilog_code.splitlines()
    prop_counts = defaultdict(int)
    renamed_props = {}
    updated_lines = []

    for line in lines:
        # Match property declarations
        decl_match = prop_decl_pattern.search(line)
        if decl_match:
            name = decl_match.group(1)
            prop_counts[name] += 1
            if prop_counts[name] > 1:
                new_name = f"{name}_{prop_counts[name] - 1}"
                renamed_props[name] = renamed_props.get(name, []) + [new_name]
                line = line.replace(f"property {name}", f"property {new_name}")
        else:
            # Match assert statements and rename if necessary
            assert_match = assert_pattern.search(line)
            if assert_match:
                name = assert_match.group(1)
                if name in renamed_props and len(renamed_props[name]) >= prop_counts[name] - 1:
                    # Use the latest version
                    new_name = renamed_props[name][-1]
                    line = line.replace(f"assert property ({name})", f"assert property ({new_name})")

        updated_lines.append(line)

    return "\n".join(updated_lines)

# Example prompt database...............
prompt_database = [
    "Enhance coverage by adding reset conditions.",
    "Add corner case assertions for boundary values.",
    "Include sequential behavior checks.",
    "Cover unreachable states if any.",
    "Extend assertions to multi-cycle paths."
]

def main():

    print("+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+")
    print("LASSO: LLM-Aided Security Property Generation for Assertion-based SoC Verification")
    print("                         Version: LASSO-1.0 (08012025)                            ")
    print("         D. R. Ankireddy*, S. Paria*, A. Dasgupta, S. Ray, and S. Bhunia.         ")
    print("                    Copyright : University of Florida, FL, USA                    ")
    print("+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+-+")

    parser = argparse.ArgumentParser(description="User Provided Arguments")

    parser.add_argument('--d', '--dir', type=str, dest='dir', required=True, help='File directory')
    parser.add_argument('--e', '--exedir', type=str, dest='exedir', required=True, help='Execution directory')
    parser.add_argument('--t', '--top', type=str, dest='top', required=True, help='Top-level module name')
    parser.add_argument('--c', '--config', type=str, dest='config', required=True, help='Config JSON file path')
    parser.add_argument('--s', '--specs', type=str, dest='specs', required=False, help='JSON file provided by user')
    parser.add_argument('--th', '--threshold', type=float, dest='threshold', required=False, help='Setting the Threshold value')
    parser.add_argument('--rag', action='store_true', required=False, help='RAG to be used or not')
    parser.add_argument('--doc', type=str, required=False, help='Doc file required for RAG')


    args = parser.parse_args()

    #extract clk and rst name from specs file
    clk_name = "clk"
    rst_name = "rst"
    
    #setting the threshold
    if args.threshold is None:
        print("Setting default threshold value to 90.0%...")
        threshold = 90.0  #default threshold
    else:
        threshold = float(args.threshold)

    #also extract relevant info from specs file fore respective IP (top module)

    validate_args(args)
    keys_list = read_config_json(str(args.config))
    
    if keys_list['openai.api_key'].strip() != "":
        openai.api_key = keys_list['openai.api_key']
        print("Setting OpenAI API Key...")
        #print(keys_list['openai.api_key'])
    else:
        print("[ERROR] OpenAI API Key not set..Please provide the key in config.json file and re-run the code.")
        print("Exiting...")
        sys.exit(1)

    if keys_list['jaspergold_path'].strip() != "":
        print("Setting JasperGold Path...")
        os.system(f"export PATH={keys_list['jaspergold_path']}:$PATH")
        #print(keys_list['jaspergold_path'])
    else:
        print("[ERROR] JasperGold Path not specified..Please provide the path in config.json file and re-run the code.")
        print("Exiting...")
        sys.exit(1)


    if args.rag is True:
        docx_file = args.doc
        knowledge_base = load_knowledge_base_from_docx(docx_file)
        print("RAG in progress...")
        #query = input("Enter your query: ")  #human intervention
        query = "Execute and extract relevant info based on the context"
        rag_response = rag_query(query, knowledge_base)
        #print("\n--- RAG Answer ---\n")
        #print(rag_response)


    files = os.listdir(args.dir)
    verilog_files = [f for f in files if f.endswith('.v')]
    all_modules = {}

    for file_name in verilog_files:
        file_path = os.path.join(args.dir, file_name)
        print(f"Processing file: {file_name} from {args.dir}")
        extracted_modules = extract_verilog_modules(file_path)
        all_modules[file_name] = extracted_modules

    all_modules_flat = {}
    for file_modules in all_modules.values():
        all_modules_flat.update(file_modules)
   
    # Set top module
    top_module = args.top

    subdir_path = os.path.join(args.exedir, top_module)
    
    # Check if the subdirectory already exists
    if os.path.exists(subdir_path):
        print(f"Directory '{subdir_path}' already exists. Replacing it...")
        # Remove the existing directory
        shutil.rmtree(subdir_path)

    # Create the new subdirectory
    os.makedirs(subdir_path)
    exedir = subdir_path

    print(f"Extracting hierarchy for top module: {top_module}")
    relevant_modules = get_module_hierarchy(top_module, all_modules_flat)

    for mod_name in relevant_modules:
        print(f"Found module: {mod_name}")
    # for module_name, module_code in relevant_modules.items():
    #     print(module_name)
    
    #read design specs from json file
    ip_data = None
    rag_response = None
    if args.specs is not None:
        design_data = load_design_specs(args.specs)
        print("Extracting IP-level data from Design Specs...")
        ip_data = extract_ip_info(design_data,top_module)
        #print(ip_data)

    #print(relevant_modules)

    # for file_name, modules in all_modules.items():
    #     print(f"\n====== Identifying all Module(s) from {file_name} ======")
    for module_name, module_code in relevant_modules.items():
        # if module_name == top_module:
        #     continue
        print("Analyzing the modules...")
        print("----------------------------------------------------")
        print(f"> Module: {module_name}")
        print("----------------------------------------------------")
        print(f"\nGenerating prompts for Module: {module_name}")
        # print(module_code)
        print(f"Generating SVAs for Module: {module_name}")
    
        hold_sva = []
        itr = 0
        err_flag = 0
        sva_response = generate_sva(module_code,ip_data,rag_response)
        #print(sva_response)
        assertions = extract_assertions(sva_response)  # Extract only assertions
        valid_assertions = validate_assertions(assertions)  # check valididty
        hold_sva = valid_assertions
        hier_modules = get_module_hierarchy(module_name, all_modules_flat)
        sva_file_name = write_valid_assertions(valid_assertions,module_name,module_code,hier_modules,exedir,itr)  # Save assertions to file
        sva_file_name_all_modules = write_hier_modules(sva_file_name,module_name,hier_modules,exedir,itr)

        if valid_assertions:
            #sva_file_name = "run/expand_key_type_A_192_w_assertions.sv"
            # jg_tcl_file_name = generate_jg_tcl_script(module_name,hier_modules,sva_file_name_all_modules,exedir,clk_name, rst_name,itr)
            # os.system("chmod -R 777 jgproject")
            # jg_result = run_jaspergold(jg_tcl_file_name)
            jg_cov_tcl_file_name = generate_jg_coverage_script(module_name,hier_modules,sva_file_name_all_modules,exedir,clk_name,rst_name,itr)
            #os.system("rm -rf jgproject")
            jg_checker_cov_result, jg_stimuli_cov_result, jg_formal_cov_result, err_flag = run_jg_get_coverage(jg_cov_tcl_file_name)
            jg_checker_cov_result = float(jg_checker_cov_result.split('%')[0])
            jg_stimuli_cov_result = float(jg_stimuli_cov_result.split('%')[0])
            jg_formal_cov_result = float(jg_formal_cov_result.split('%')[0])
            print(f"Coverage Achieved: Formal: {jg_formal_cov_result}% Checker: {jg_checker_cov_result}% Stimuli: {jg_stimuli_cov_result}%")
            while jg_checker_cov_result is not None and jg_checker_cov_result < threshold and itr < len(prompt_database):          #Iterative improvement
                print(f"Current checker coverage {jg_checker_cov_result}%, which is below threshold {threshold}%. Trying next prompt...")
                new_prompt = prompt_database[itr]
                sva_response = generate_sva(module_code,ip_data,rag_response)
                #print(sva_response)
                assertions = extract_assertions(sva_response)  # Extract assertions
                valid_assertions = validate_assertions(assertions)  # check valididty
                if err_flag == 1:  #Error occurred during JasperGold run
                    hold_sva = []
                hold_sva = hold_sva + valid_assertions
                sva_file_name = write_valid_assertions(hold_sva,module_name,module_code,hier_modules,exedir,itr)  # Save assertions to file
                sva_file_name_all_modules = write_hier_modules(sva_file_name,module_name,hier_modules,exedir,itr)
                if valid_assertions:
                    #sva_file_name = "run/expand_key_type_A_192_w_assertions.sv"
                    # jg_tcl_file_name = generate_jg_tcl_script(module_name,hier_modules,sva_file_name_all_modules,exedir,clk_name, rst_name,itr)
                    # os.system("chmod -R 777 jgproject")
                    # jg_result = run_jaspergold(jg_tcl_file_name)
                    jg_cov_tcl_file_name = generate_jg_coverage_script(module_name,hier_modules,sva_file_name_all_modules,exedir,clk_name,rst_name,itr)
                    #os.system("rm -rf jgproject")
                    jg_checker_cov_result, jg_stimuli_cov_result, jg_formal_cov_result, err_flag  = run_jg_get_coverage(jg_cov_tcl_file_name)
                    jg_checker_cov_result = float(jg_checker_cov_result.split('%')[0])
                    jg_stimuli_cov_result = float(jg_stimuli_cov_result.split('%')[0])
                    jg_formal_cov_result = float(jg_formal_cov_result.split('%')[0])
                    print(f"Coverage Achieved: Formal: {jg_formal_cov_result}% Checker: {jg_checker_cov_result}% Stimuli: {jg_stimuli_cov_result}%")

                itr += 1
            if jg_checker_cov_result is not None and jg_checker_cov_result >= threshold:
                print(f"Final Coverage Achieved: Formal: {jg_formal_cov_result}% Checker: {jg_checker_cov_result}% (>= {threshold}%) Stimuli: {jg_stimuli_cov_result}%")
            else:
                print(f"Coverage still below threshold after trying all prompts. Final coverage: Formal: {jg_formal_cov_result}% Checker: {jg_checker_cov_result}% Stimuli: {jg_stimuli_cov_result}%")

    print("Exiting...")

if __name__ == "__main__":
    main()
