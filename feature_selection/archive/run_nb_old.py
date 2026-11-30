import nbformat, time, sys
from nbclient import NotebookClient
p="feature_selection_workbook_v4.ipynb"
nb=nbformat.read(p,as_version=4)
t=time.time()
c=NotebookClient(nb,timeout=900,kernel_name="python3",allow_errors=True,resources={"metadata":{"path":"."}})
c.execute()
print("total secs",round(time.time()-t))
nbformat.write(nb,"executed.ipynb")
for i,cell in enumerate(nb.cells):
    if cell.cell_type!="code": continue
    for o in cell.get("outputs",[]):
        if o.output_type=="error":
            print(f"--- ERROR cell {i}: {o.ename}: {o.evalue[:300]}")
