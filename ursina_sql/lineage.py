import sqlglot
from sqlglot import exp
from typing import List, Dict, Any

class ASTLineageTracker:
    def __init__(self):
        self.equivalence_classes = []

    def detect_master_cues(self, ast_root: exp.Expression) -> List[Dict[str, Any]]:
        self.walk(ast_root)
        return self.equivalence_classes

    def walk(self, node):
        if isinstance(node, exp.Union):
            print("DEBUG LINEAGE: FOUND UNION!", type(node.left), type(node.right))
            # Check if this is a single-attribute projection union
            if isinstance(node.left, exp.Select) and isinstance(node.right, exp.Select):
                left_exprs = node.left.expressions
                right_exprs = node.right.expressions
                print("DEBUG LINEAGE: EXPRS", left_exprs, right_exprs)
                
                # Plan 11 constraint: EXACTLY ONE core text attribute
                # (For now, we assume if it's 1 attribute, it's the master cue)
                if len(left_exprs) == 1 and len(right_exprs) == 1:
                    left_col = left_exprs[0]
                    right_col = right_exprs[0]
                    
                    # Extract raw column name (handle Aliases)
                    def extract_col(e):
                        if isinstance(e, exp.Alias):
                            return e.this.name if hasattr(e.this, 'name') else str(e.this)
                        elif isinstance(e, exp.Column):
                            return e.name
                        return str(e)
                        
                    def extract_table(select_node):
                        from_node = select_node.args.get("from_") or select_node.args.get("from")
                        # Handle FROM table
                        if from_node and hasattr(from_node.this, "name"):
                            return from_node.this.name
                        return None
                        
                    l_table = extract_table(node.left)
                    r_table = extract_table(node.right)
                    l_col = extract_col(left_col)
                    r_col = extract_col(right_col)
                    
                    master_name = None
                    if isinstance(left_col, exp.Alias):
                         master_name = left_col.alias
                    elif isinstance(right_col, exp.Alias):
                         master_name = right_col.alias
                    else:
                         master_name = l_col

                    if l_table and r_table and l_col and r_col:
                        self.equivalence_classes.append({
                            "master": master_name,
                            "parents": [
                                {"table": l_table, "column": l_col},
                                {"table": r_table, "column": r_col}
                            ]
                        })

        if hasattr(node, "args"):
            for k, v in node.args.items():
                if isinstance(v, list):
                    for i in v:
                        if hasattr(i, "args"): self.walk(i)
                elif hasattr(v, "args"):
                    self.walk(v)
