import nbformat, re, sys
ORDER = ["b00_header","b01_core","b02_oracle_runtime","b03_methods","b04_generator","b05_agentdojo","b06_tau2","b07_tests","b07b_tests_v2","b07c_parser_tests",
         "b08_llm","b09_suite_g1","b10_n1_regression","b11_greedy_vs_exact","b12_scalability","b13_policy_stress","b14_audit",
         "b15_models","b16_agentdojo_replay","b17_live_agentdojo","b18_tau2_audit","b19_report"]
src = "\n".join(open(f"{o}.py").read() for o in ORDER)
if len(sys.argv) > 1:
    open(sys.argv[1], "w").write(src); sys.exit()
cells = []
for chunk in re.split(r"^# %%", src, flags=re.M):
    if not chunk.strip():
        continue
    if chunk.startswith(" [markdown]"):
        body = chunk[len(" [markdown]"):].strip("\n")
        cells.append(nbformat.v4.new_markdown_cell("\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in body.splitlines())))
    else:
        cells.append(nbformat.v4.new_code_cell(chunk.strip("\n")))
nb = nbformat.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                                                     "language_info": {"name": "python"}, "kaggle": {"accelerator": "gpu", "isInternetEnabled": True}})
nbformat.write(nb, "../NormGuard_MAS_v3_Kaggle.ipynb"); print(len(cells), "cells")
