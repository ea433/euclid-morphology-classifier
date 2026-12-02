import pandas as pd
from working_code.prepare_dataset import CSV_PATH

df = pd.read_csv(CSV_PATH, dtype=str)
df.columns = df.columns.str.strip()
row = df[df["object_id"].str.strip() == "-578814675512319752"]
print(row[["tile_index", "object_id"]].T)
print(row.filter(like="smooth-or-featured").T)

'''
Previously returned this galaxy as a smooth-or-featured_featured-or-disk_fraction, running code gives the following values:
                           7722
tile_index            102018666
object_id   -578814675512319752
                                                    7722
smooth-or-featured_smooth_fraction            0.49316406
smooth-or-featured_featured-or-disk_fraction  0.14587402
smooth-or-featured_problem_fraction           0.36083984
'''