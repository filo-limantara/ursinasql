from __future__ import annotations
import copy
from typing import Union, Optional, List, Dict, Any

class BaseNode():
    def __init__(self, compile_ctx:Union[Any,None]=None, parent:Union[Any,None]=None):
        
        self.compile_ctx = compile_ctx
        self.parent = parent
        
        # set args as self attributes
        # for i, arg in enumerate(args): setattr(self, f"{i}", arg)
        self.ppssa_ctx = None # ursina_torch_ssa_context
        self.output = None # str

    def set_parent(self, parent:Union[Any,None]):
        self.parent = parent

    def set_compile_ctx(self, compile_ctx:Union[Any,None]):
        self.compile_ctx = compile_ctx

    def get_ancestors(self, ancestor_name:str):
      # traverse parent context until ancestor_name is found
      # do not use recursion to prevent stack overflow
      
      _curr_parent = self.parent
      if _curr_parent is None: return None
      # short circuit if parent is ancestor
      if _curr_parent.__class__.__name__ == ancestor_name: return _curr_parent
      
      while _curr_parent is not None: # prevent stack overflow
        _curr_parent = _curr_parent.parent
        if _curr_parent is None: return None
        if _curr_parent.__class__.__name__ == ancestor_name: return _curr_parent

      # no parent is found
      return None

    def get_parent(self):
        return self.parent

    def get_compile_ctx(self):
        return self.compile_ctx

    # basic autocomplete to fully determine compilation information
    def autocomplete(self, visited_stack={}):
        # logging to find infinite loop
        print(f"DEBUG: visiting {self.__class__.__name__} id:{id(self)}")
        if visited_stack.get(id(self)) == True: #raise Exception(f"Infinite loop detected at {self.__class__.__name__} id:{id(self)}")
          return True #already processed prevent infinite loop

        try:
          # autocomplete all attibutes except parent and compile_ctx
          child_completed_flag = True # flag to determine if all children are completed

          for attr in self.__dict__: 
              #if attr not in ['parent', 'compile_ctx', 'output', 'ids', 'ppssa_ctx', 'identifiers']: 
              
              # Checks if it is a BaseNode or a List
              val = self.__dict__[attr]
              
              # Exclude specific attributes to prevent cycles
              if attr in [
                'parent', 'compile_ctx', 'output', 
                'ids', 'ppssa_ctx', 'identifiers'
              ]: continue

              is_node = isinstance(val, BaseNode)
              is_list = isinstance(val, list)
              
              if is_node or is_list:
                  
                  if type(val) in [str, int, float, bool]: continue # skip primitive types
                  if val is None: continue
                  
                  # Handle List
                  if is_list:
                      for item in val:
                          if hasattr(item, 'autocomplete'):
                              item.ppssa_ctx = self.ppssa_ctx
                              child_completed_flag = child_completed_flag and item.autocomplete(visited_stack)
                      continue
                  
                  if hasattr(val, 'autocomplete'):
                      print(f"DEBUG: {self.__class__.__name__} visiting attr '{attr}' type {type(val).__name__} id:{id(val)}")
                      val.ppssa_ctx = self.ppssa_ctx
                      child_completed_flag = child_completed_flag and val.autocomplete(visited_stack)
                  else:
                      # Optional: warn or ignore?
                      pass
                  
          # autocomplete yourself
          completed_flag = False
          if child_completed_flag: 
            completed_flag = self.main()
            visited_stack[id(self)] = True # mark as visited only after main() is called

          return completed_flag
        except Exception as e:
            class_name = self.__class__.__name__
            raise Exception(f"Error in {class_name}.autocomplete: {e}")

    # final rendering of code (supposed to be one pass child-parent only)
    def compile(self, visited_stack={}):

        print(f"DEBUG: compiling {self.__class__.__name__} id:{id(self)}")
        if visited_stack.get(id(self)) == True: #raise Exception(f"Infinite loop detected at {self.__class__.__name__} id:{id(self)}")
          return True #already processed prevent infinite loop

        # compile all attibutes except parent and compile_ctx
        for attr in self.__dict__: 
            if attr not in ['parent', 'compile_ctx']: 
                val = self.__dict__[attr]
                
                if isinstance(val, list):
                     for item in val:
                          if item is not None and hasattr(item, 'compile'):
                               item.compile(visited_stack)
                     continue

                if val is not None and hasattr(val, 'compile'):
                    val.compile(visited_stack)

        # compile yourself
        self.generate()
        visited_stack[id(self)] = True # mark as visited only after main() is called
        return self.output

    def main(self): # this needs to be implemented for any class
      # should not call autocomplete() or compile() to prevent infinite loop
      class_name = self.__class__.__name__
      raise NotImplementedError(f"main() must be implemented for '{class_name}' class")

    def generate(self): # this needs to be implemented for any class
      # should not call autocomplete() or compile() to prevent infinite loop
      class_name = self.__class__.__name__
      raise NotImplementedError(f"generate() must be implemented for '{class_name}' class")

class PipeNode(BaseNode) : # this node actually just pass the value up
  def __init__(self, compile_ctx, parent:Union[Any,None]=None, val:Union[Any,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.val = val

  def main(self):
      if self.val is not None:
          # If child (val) has computed output (variable name), propagate it up
          if hasattr(self.val, 'output'):
               self.output = self.val.output
          else:
               self.output = self.val
          
          # Propagate Context Up
          if hasattr(self.val, 'ppssa_ctx'):
              self.ppssa_ctx = self.val.ppssa_ctx
      return True
  def generate(self): 
      if self.val is not None:
          if hasattr(self.val, 'output'):
               self.output = self.val.output
          else:
               self.output = self.val
      else:
          self.output = None

class start(PipeNode) : pass
class string(PipeNode) : pass
class number(PipeNode) : pass
class expr(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None, core_expr:Union['core_expr',None]=None, configured_expr:Union['configured_expr',None]=None):
    super().__init__(compile_ctx, parent)
    self.core_expr = core_expr
    self.configured_expr = configured_expr
    
  def main(self):
      if self.core_expr:
          self.core_expr.ppssa_ctx = self.ppssa_ctx
          if not self.core_expr.autocomplete(): return False
          self.output = self.core_expr.output
          # Propagate raw name
          if hasattr(self.core_expr, 'raw_column_name'):
              self.raw_column_name = self.core_expr.raw_column_name
          self.ppssa_ctx = self.core_expr.ppssa_ctx
      elif self.configured_expr:
          self.configured_expr.ppssa_ctx = self.ppssa_ctx
          if not self.configured_expr.autocomplete(): return False
          self.output = self.configured_expr.output
          self.ppssa_ctx = self.configured_expr.ppssa_ctx
      return True

  def generate(self):
      print("DEBUG: expr.generate called")
      if self.core_expr:
          self.core_expr.generate()
          self.output = self.core_expr.output
      elif self.configured_expr:
          self.configured_expr.generate()
          self.output = self.configured_expr.output

class stmts(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , stmt:Union[list[stmt],None] = None): 
    super().__init__(compile_ctx, parent)
    self.stmt = stmt if isinstance(stmt, list) else [stmt] if stmt else []
  def main(self):
    return True
  def generate(self):
      print("DEBUG: stmts.generate called")
      op = []
      for s in self.stmt:
          if hasattr(s, 'output') and s.output:
              op.append(str(s.output))
      self.output = "\n".join(op)
      raise NotImplementedError("generate() must be implemented for stmts class")

class stmt(PipeNode) : pass

class expr_config_clause(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , expr_configs:Union['expr_configs',None]=None ): 
    super().__init__(compile_ctx, parent)
    self.expr_configs = expr_configs
  def main(self):
      if self.expr_configs:
          self.expr_configs.ppssa_ctx = self.ppssa_ctx
          if not self.expr_configs.autocomplete(): return False
          self.output = self.expr_configs.output
      else:
          self.output = {}
      return True

  def generate(self):
      if self.expr_configs:
          self.expr_configs.generate()
          self.output = f"dict({self.expr_configs.output})"
      else:
          self.output = "dict()"

class configured_expr(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , expr_config_clause:Union[expr_config_clause,None]=None , core_expr:Union['core_expr',None]=None ): 
    super().__init__(compile_ctx, parent)
    self.expr_config_clause = expr_config_clause
    self.core_expr = core_expr
  def main(self):
      if self.core_expr:
          self.output = self.core_expr.output
          if hasattr(self.core_expr, 'raw_column_name'):
              self.raw_column_name = self.core_expr.raw_column_name
      return True
  def generate(self):
      print("DEBUG: configured_expr.generate called")
      if self.core_expr:
          self.core_expr.generate()
          code = self.core_expr.output
          
          if self.expr_config_clause:
              self.expr_config_clause.generate()
              config = self.expr_config_clause.output
              
              if isinstance(code, tuple) and len(code) == 2:
                  self.output = (code[0], f"{code[1]}.set_config({config})")
              else:
                  self.output = f"{code}.set_config({config})"
          else:
              self.output = code
      elif self.expr_config_clause:
          # Configuration only (e.g. for parameters)
          self.expr_config_clause.generate()
          config = self.expr_config_clause.output
          self.output = f".set_config({config})"

class expr_configs(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , expr_config_assignment:Union[list['expr_config_assignment'],None]=None): 
    super().__init__(compile_ctx, parent)
    self.expr_config_assignment = expr_config_assignment if isinstance(expr_config_assignment, list) else [expr_config_assignment] if expr_config_assignment else []
  def main(self):
      res = {}
      if self.expr_config_assignment:
          for item in self.expr_config_assignment:
              item.ppssa_ctx = self.ppssa_ctx
              if not item.autocomplete(): return False
              if isinstance(item.output, tuple):
                  k, v = item.output
                  res[k] = v
      self.output = res
      return True

  def generate(self):
      res = []
      if self.expr_config_assignment:
           for item in self.expr_config_assignment:
               item.generate()
               if isinstance(item.output, tuple):
                   k, v = item.output
                   res.append(f"{k} = {v}")
      self.output = ", ".join(res)

class expr_config_assignment(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , var_name:Union['var_name',None]=None , generic_expr:Union['generic_expr',None]=None ): 
    super().__init__(compile_ctx, parent)
    self.var_name = var_name
    self.generic_expr = generic_expr
  def main(self):
      if self.var_name and self.generic_expr:
          self.var_name.ppssa_ctx = self.ppssa_ctx
          if not self.var_name.autocomplete(): return False
          
          self.generic_expr.ppssa_ctx = self.ppssa_ctx
          if not self.generic_expr.autocomplete(): return False
          
          self.output = (self.var_name.output, self.generic_expr.output)
      return True
  def generate(self):
      if self.var_name and self.generic_expr:
          self.var_name.generate()
          self.generic_expr.generate()
          self.output = (self.var_name.output, self.generic_expr.output)

class json_value(PipeNode): pass
class core_expr(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None, generic_expr:Union['generic_expr',None]=None, column_identifier:Union['column_identifier',None]=None, select_expr_seq:Union['select_expr_seq', None]=None, with_expr_seq:Union['with_expr_seq', None]=None, expr_brac:Union['expr_brac', None]=None ): 
    super().__init__(compile_ctx, parent)
    self.generic_expr = generic_expr
    self.column_identifier = column_identifier
    self.select_expr_seq = select_expr_seq
    self.with_expr_seq = with_expr_seq
    self.expr_brac = expr_brac
    
  def main(self):
      # print(f"DEBUG CORE_EXPR: generic={self.generic_expr}, col={self.column_identifier}, sub={self.select_expr_seq}")
      if self.generic_expr:
          self.generic_expr.ppssa_ctx = self.ppssa_ctx
          if not self.generic_expr.autocomplete(): return False
          self.output = self.generic_expr.output
          if hasattr(self.generic_expr, 'raw_column_name'): self.raw_column_name = self.generic_expr.raw_column_name
          self.ppssa_ctx = self.generic_expr.ppssa_ctx
          return True
      elif self.column_identifier:
          self.column_identifier.ppssa_ctx = self.ppssa_ctx
          if not self.column_identifier.autocomplete(): return False
          self.output = self.column_identifier.output
          # Propagate raw name
          if hasattr(self.column_identifier, 'raw_column_name'):
              self.raw_column_name = self.column_identifier.raw_column_name
          self.ppssa_ctx = self.column_identifier.ppssa_ctx
          return True
      elif self.select_expr_seq:
          # Subquery case?
          self.select_expr_seq.ppssa_ctx = self.ppssa_ctx
          if not self.select_expr_seq.autocomplete(): return False
          self.output = self.select_expr_seq.output
          self.ppssa_ctx = self.select_expr_seq.ppssa_ctx
          return True
      elif self.with_expr_seq:
          self.with_expr_seq.ppssa_ctx = self.ppssa_ctx
          if not self.with_expr_seq.autocomplete(): return False
          self.output = self.with_expr_seq.output
          self.ppssa_ctx = self.with_expr_seq.ppssa_ctx
          return True
      elif self.expr_brac:
          self.expr_brac.ppssa_ctx = self.ppssa_ctx
          if not self.expr_brac.autocomplete(): return False
          self.output = self.expr_brac.output
          if hasattr(self.expr_brac, 'raw_column_name'): self.raw_column_name = self.expr_brac.raw_column_name
          self.ppssa_ctx = self.expr_brac.ppssa_ctx
          return True

      return True

  def generate(self):
      print("DEBUG: core_expr.generate called")
      if self.generic_expr:
          self.generic_expr.generate()
          self.output = self.generic_expr.output
      elif self.column_identifier:
          self.column_identifier.generate()
          self.output = self.column_identifier.output
      elif self.select_expr_seq:
          self.select_expr_seq.generate()
          self.output = self.select_expr_seq.output
      elif self.with_expr_seq:
          self.with_expr_seq.generate()
          self.output = self.with_expr_seq.output
      elif self.expr_brac:
          self.expr_brac.generate()
          self.output = self.expr_brac.output

class expr_brac(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , expr:Union[expr,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.expr = expr
  def main(self):
    raise NotImplementedError("main() must be implemented for expr_brac class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for expr_brac class")

class var_decl_stmt(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , var_name:Union['var_name',None]=None , var_types:Union['var_types',None]=None , var_assignment_clause:Union['var_assignment_clause',None]=None ): 
    super().__init__(compile_ctx, parent)
    self.var_name = var_name
    self.var_types = var_types
    self.var_assignment_clause = var_assignment_clause
  def main(self):
    raise NotImplementedError("main() must be implemented for var_decl_stmt class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for var_decl_stmt class")
class var_name(PipeNode) : pass

class var_assignment_clause(PipeNode) : pass

class var_assignment_expr(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , expr:Union[expr,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.expr = expr
  def main(self):
    raise NotImplementedError("main() must be implemented for var_assignment_expr class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for var_assignment_expr class")
class var_types(PipeNode) : pass

class with_expr_seq(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , with_clauses:Union['with_clauses',None]=None , select_expr_seq:Union['select_expr_seq',None]=None ): 
    super().__init__(compile_ctx, parent)
    self.with_clauses = with_clauses
    self.select_expr_seq = select_expr_seq
  def main(self):
      if self.with_clauses:
           self.with_clauses.ppssa_ctx = self.ppssa_ctx
           if not self.with_clauses.autocomplete(): return False
           # result of with_clauses is typically context update or side effects
           
      if self.select_expr_seq:
           self.select_expr_seq.ppssa_ctx = self.ppssa_ctx
           if not self.select_expr_seq.autocomplete(): return False
           self.output = self.select_expr_seq.output
           self.ppssa_ctx = self.select_expr_seq.ppssa_ctx
      return True
  def generate(self):
      self.with_clauses.generate()
      current_with = self.with_clauses.output
      
      rest = ""
      rest_var = ""
      if self.select_expr_seq:
          self.select_expr_seq.generate()
          if isinstance(self.select_expr_seq.output, tuple):
              rest_code, rest_var = self.select_expr_seq.output
              rest = rest_code
          else:
              rest = self.select_expr_seq.output
          
      parts = []
      if current_with: parts.append(str(current_with))
      if rest: parts.append(str(rest))
      if rest_var: parts.append(str(rest_var))
      
      self.output = "\n".join(parts)

class with_clauses(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , with_item:Union[list['with_item'],None]=None): 
    super().__init__(compile_ctx, parent)
    self.with_item = with_item if isinstance(with_item, list) else [with_item] if with_item else []
  def main(self):
      if self.with_item:
          items = self.with_item if isinstance(self.with_item, list) else [self.with_item]
          for item in items:
              item.ppssa_ctx = self.ppssa_ctx
              if not item.autocomplete(): return False
      return True
  def generate(self):
      clauses = []
      if self.with_item:
          items = self.with_item if isinstance(self.with_item, list) else [self.with_item]
          for item in items:
              item.generate()
              clauses.append(item.output)
      self.output = "\n".join(clauses)
class with_item(PipeNode) : pass

class parameter_with_clause(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , CNAME:Union['CNAME',None]=None , parameter_with_expr:Union['parameter_with_expr',None]=None , configured_expr:Union['configured_expr', None]=None): 
    super().__init__(compile_ctx, parent)
    self.CNAME = CNAME
    self.parameter_with_expr = parameter_with_expr
    self.configured_expr = configured_expr

  def main(self):
      return True

  def generate(self):
      name = self.CNAME
      args = ""
      if self.parameter_with_expr:
          self.parameter_with_expr.generate()
          args = self.parameter_with_expr.output
      
      config = ""
      if self.configured_expr:
          self.configured_expr.generate()
          config = self.configured_expr.output
      
      # Assuming p is a variable that needs to be assigned, or we use a temporary placeholder
      # For now, let's try assuming p needs to be assigned the dict of params. 
      # But args is k=v, k=v.
      # So p = dict(args) might be safer?
      # Or if p is a function, p(args). 
      # Let's keep p(args) but rely on newline separator from with_clauses
      self.output = f"{name}({args}){config}"
class single_parameter_with_clause(PipeNode) : pass

class single_parameter_with_clause_named(PipeNode) : pass

class single_parameter_with_clause_aliased(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , parameter_name:Union['parameter_name',None]=None , parameter_alias:Union['parameter_alias',None]=None , with_expr:Union['with_expr',None]=None ): 
    super().__init__(compile_ctx, parent)
    self.parameter_name = parameter_name
    self.parameter_alias = parameter_alias
    self.with_expr = with_expr
  def main(self):
    raise NotImplementedError("main() must be implemented for single_parameter_with_clause_aliased class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for single_parameter_with_clause_aliased class")
class parameter_name(PipeNode) : pass
class parameter_alias(PipeNode) : pass

class parameter_with_expr(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , parameter_decl_seq:Union['parameter_decl_seq',None]=None ): 
    super().__init__(compile_ctx, parent)
    self.parameter_decl_seq = parameter_decl_seq
  def main(self):
      if self.parameter_decl_seq:
          self.output = self.parameter_decl_seq.output
      else:
          self.output = ""
      return True

  def generate(self):
      if self.parameter_decl_seq:
          self.parameter_decl_seq.generate()
          self.output = self.parameter_decl_seq.output
      else:
          self.output = ""

class parameter_decl_seq(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , parameter_decl:Union[list['parameter_decl'],None]=None): 
    super().__init__(compile_ctx, parent)
    self.parameter_decl = parameter_decl
  def main(self):
      params = []
      if self.parameter_decl:
          items = self.parameter_decl if isinstance(self.parameter_decl, list) else [self.parameter_decl]
          for item in items:
              params.append(item.output)
      self.output = ", ".join(params)
      return True

  def generate(self):
      params = []
      if self.parameter_decl:
          items = self.parameter_decl if isinstance(self.parameter_decl, list) else [self.parameter_decl]
          for item in items:
              params.append(item.output)
      self.output = ", ".join(params)
class parameter_decl(PipeNode) : pass

class optimized_inplace_parameter_decl(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , udf_expr:Union['udf_expr',None]=None , CNAME:Union['CNAME',None]=None ): 
    super().__init__(compile_ctx, parent)
    self.udf_expr = udf_expr
    self.CNAME = CNAME
  def main(self):
    raise NotImplementedError("main() must be implemented for optimized_inplace_parameter_decl class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for optimized_inplace_parameter_decl class")

class optimized_parameter_decl(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , udf_expr:Union['udf_expr',None]=None , CNAME:Union['CNAME',None]=None ): 
    super().__init__(compile_ctx, parent)
    self.udf_expr = udf_expr
    self.CNAME = CNAME
  def main(self):
      self.udf_expr.ppssa_ctx = self.ppssa_ctx
      if not self.udf_expr.autocomplete(): return False
      
      name = self.CNAME
      type_name = self.udf_expr.output
      self.output = f"{name}: {type_name}"
      return True

  def generate(self):
      self.udf_expr.generate()
      name = self.CNAME
      type_name = self.udf_expr.output
      # Use = instead of : for kwargs
      self.output = f"{name}={type_name}"

class simple_parameter_decl(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , udf_expr:Union['udf_expr',None]=None , CNAME:Union['CNAME',None]=None ): 
    super().__init__(compile_ctx, parent)
    self.udf_expr = udf_expr
    self.CNAME = CNAME
  def main(self):
      self.udf_expr.ppssa_ctx = self.ppssa_ctx
      if not self.udf_expr.autocomplete(): return False
      
      # CNAME is a string (Token) or has output?
      # In ursinasql_transpiler.py, CNAME returns str(items).
      # But in __init__, it is assigned to self.CNAME.
      # If CNAME is just a string, we use it directly.
      # If it's a Node, we call autocomplete.
      # Checking logic in ursinasql_transpiler.py: 
      # "def CNAME(self, items): return str(items)"
      # So it's a string.
      name = self.CNAME
      type_name = self.udf_expr.output
      self.output = f"{name}: {type_name}"
      return True

  def generate(self):
      self.udf_expr.generate()
      name = self.CNAME
      type_name = self.udf_expr.output
      self.output = f"{name}={type_name}"

class with_clause(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , table_name:Union['table_name',None]=None , with_expr:Union['with_expr',None]=None ): 
    super().__init__(compile_ctx, parent)
    self.table_name = table_name
    self.with_expr = with_expr
  def main(self):
      if self.with_expr:
          self.with_expr.ppssa_ctx = self.ppssa_ctx
          if not self.with_expr.autocomplete(): return False
          self.output = self.with_expr.output
          # We might want to register the table_name in ppssa_ctx?
          # But for now, just ensure SSA traversal.
      return True
  def generate(self):
      name = self.table_name.output if hasattr(self.table_name, 'output') else str(self.table_name)
      if self.with_expr:
          self.with_expr.generate()
          if isinstance(self.with_expr.output, tuple):
              code, res = self.with_expr.output
              content = f"{code}\n{res}"
              # Important: if content is a statement block ending with expression,
              # we want assignment to the result.
              # But code statements must come BEFORE assignment.
              # So:
              # code
              # name = res
              self.output = f"{code}\n{name} = {res}"
          else:
              content = self.with_expr.output
              self.output = f"{name} = {content}"
      else:
          self.output = f"{name} = "
      
class with_expr(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , select_expr_seq:Union['select_expr_seq',None]=None ): 
    super().__init__(compile_ctx, parent)
    self.select_expr_seq = select_expr_seq
  def main(self):
      if self.select_expr_seq:
          self.select_expr_seq.ppssa_ctx = self.ppssa_ctx
          if not self.select_expr_seq.autocomplete(): return False
          self.output = self.select_expr_seq.output
          # Propagate ppssa_ctx up? Usually not needed if it's just producing result.
      return True
  def generate(self):
      print("DEBUG: with_expr.generate called")
      if self.select_expr_seq:
          self.select_expr_seq.generate()
          self.output = self.select_expr_seq.output
          print(f"DEBUG: with_expr output: {self.output}")
      else:
          self.output = ""

class select_expr_seq(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , select_expr:Union[list['select_expr'],None]=None): 
    super().__init__(compile_ctx, parent)
    self.select_expr = select_expr if isinstance(select_expr, list) else [select_expr] if select_expr else []
  def main(self):

      if self.select_expr:
          if len(self.select_expr) == 1:
              self.select_expr[0].ppssa_ctx = self.ppssa_ctx
              if not self.select_expr[0].autocomplete(): return False
              self.output = self.select_expr[0].output
          else:
              # UNION logic
              # TODO: Implement UNION
              pass
      return True
  def generate(self):
      print(f"DEBUG: select_expr_seq.generate called. len(select_expr)={len(self.select_expr) if self.select_expr else 0}")
      if self.select_expr and len(self.select_expr) == 1:
          self.select_expr[0].generate()
          self.output = self.select_expr[0].output
      else:
          self.output = None

class union_type(PipeNode) : pass
class union_unique(PipeNode) : pass

class union_non_unique(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None): 
    super().__init__(compile_ctx, parent)
    pass
  def main(self):
    raise NotImplementedError("main() must be implemented for union_non_unique class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for union_non_unique class")
class generic_expr(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None, vec_expr:Union['vec_expr',None]=None, str_expr:Union['str_expr',None]=None, num_expr:Union['num_expr',None]=None, map_construction:Union['map_construction',None]=None, struct_construction:Union['struct_construction',None]=None, udf_expr:Union['udf_expr',None]=None, logic_expr:Union['logic_expr',None]=None, case_expr:Union['case_expr',None]=None, ternary_expr:Union['ternary_expr',None]=None, generic_expr_brac:Union['generic_expr_brac',None]=None, column_identifier:Union['column_identifier',None]=None ): 
    super().__init__(compile_ctx, parent)
    self.vec_expr = vec_expr
    self.str_expr = str_expr
    self.num_expr = num_expr
    self.map_construction = map_construction
    self.struct_construction = struct_construction
    self.udf_expr = udf_expr
    self.logic_expr = logic_expr
    self.case_expr = case_expr
    self.ternary_expr = ternary_expr
    self.generic_expr_brac = generic_expr_brac
    self.column_identifier = column_identifier
    
  def main(self):
      # print(f"DEBUG GENERIC_EXPR: vec={self.vec_expr}")
      if self.vec_expr:
          self.vec_expr.ppssa_ctx = self.ppssa_ctx
          if not self.vec_expr.autocomplete(): return False
          self.output = self.vec_expr.output
          if hasattr(self.vec_expr, 'raw_column_name'): self.raw_column_name = self.vec_expr.raw_column_name
          self.ppssa_ctx = self.vec_expr.ppssa_ctx
      elif self.str_expr:
          self.str_expr.ppssa_ctx = self.ppssa_ctx
          if not self.str_expr.autocomplete(): return False
          self.output = self.str_expr.output
          if hasattr(self.str_expr, 'raw_column_name'): self.raw_column_name = self.str_expr.raw_column_name
          self.ppssa_ctx = self.str_expr.ppssa_ctx
      elif self.num_expr:
          self.num_expr.ppssa_ctx = self.ppssa_ctx
          if not self.num_expr.autocomplete(): return False
          self.output = self.num_expr.output
          if hasattr(self.num_expr, 'raw_column_name'): self.raw_column_name = self.num_expr.raw_column_name
          self.ppssa_ctx = self.num_expr.ppssa_ctx
      elif self.map_construction:
          self.map_construction.ppssa_ctx = self.ppssa_ctx
          if not self.map_construction.autocomplete(): return False
          self.output = self.map_construction.output
          self.ppssa_ctx = self.map_construction.ppssa_ctx
      elif self.struct_construction:
          self.struct_construction.ppssa_ctx = self.ppssa_ctx
          if not self.struct_construction.autocomplete(): return False
          self.output = self.struct_construction.output
          self.ppssa_ctx = self.struct_construction.ppssa_ctx
      elif self.udf_expr:
          self.udf_expr.ppssa_ctx = self.ppssa_ctx
          if not self.udf_expr.autocomplete(): return False
          self.output = self.udf_expr.output
          if hasattr(self.udf_expr, 'raw_column_name'): self.raw_column_name = self.udf_expr.raw_column_name
          self.ppssa_ctx = self.udf_expr.ppssa_ctx
      elif self.logic_expr:
          self.logic_expr.ppssa_ctx = self.ppssa_ctx
          if not self.logic_expr.autocomplete(): return False
          self.output = self.logic_expr.output
          self.ppssa_ctx = self.logic_expr.ppssa_ctx
      elif self.case_expr:
          self.case_expr.ppssa_ctx = self.ppssa_ctx
          if not self.case_expr.autocomplete(): return False
          self.output = self.case_expr.output
          self.ppssa_ctx = self.case_expr.ppssa_ctx
      elif self.ternary_expr:
          self.ternary_expr.ppssa_ctx = self.ppssa_ctx
          if not self.ternary_expr.autocomplete(): return False
          self.output = self.ternary_expr.output
          self.ppssa_ctx = self.ternary_expr.ppssa_ctx
      elif self.generic_expr_brac:
          self.generic_expr_brac.ppssa_ctx = self.ppssa_ctx
          if not self.generic_expr_brac.autocomplete(): return False
          self.output = self.generic_expr_brac.output
          if hasattr(self.generic_expr_brac, 'raw_column_name'): self.raw_column_name = self.generic_expr_brac.raw_column_name
          self.ppssa_ctx = self.generic_expr_brac.ppssa_ctx
      elif self.column_identifier:
          self.column_identifier.ppssa_ctx = self.ppssa_ctx
          if not self.column_identifier.autocomplete(): return False
          self.output = self.column_identifier.output
          if hasattr(self.column_identifier, 'raw_column_name'): self.raw_column_name = self.column_identifier.raw_column_name
          self.ppssa_ctx = self.column_identifier.ppssa_ctx
      return True
  def generate(self): 
      if self.vec_expr:
          self.vec_expr.generate()
          self.output = self.vec_expr.output
      elif self.str_expr:
          self.str_expr.generate()
          self.output = self.str_expr.output
      elif self.num_expr:
          self.num_expr.generate()
          self.output = self.num_expr.output
      elif self.map_construction:
          self.map_construction.generate()
          self.output = self.map_construction.output
      elif self.struct_construction:
          self.struct_construction.generate()
          self.output = self.struct_construction.output
      elif self.udf_expr:
          self.udf_expr.generate()
          self.output = self.udf_expr.output
      elif self.logic_expr:
          self.logic_expr.generate()
          self.output = self.logic_expr.output
      elif self.case_expr:
          self.case_expr.generate()
          self.output = self.case_expr.output
      elif self.ternary_expr:
          self.ternary_expr.generate()
          self.output = self.ternary_expr.output
      elif self.generic_expr_brac:
          self.generic_expr_brac.generate()
          self.output = self.generic_expr_brac.output
      elif self.column_identifier:
          self.column_identifier.generate()
          self.output = self.column_identifier.output

class vec_expr(BaseNode) : 
    def __init__(self, compile_ctx, parent:Union[Any,None]=None, vec_expr_brac=None, column_identifier=None):
        super().__init__(compile_ctx, parent)
        self.vec_expr_brac = vec_expr_brac
        self.column_identifier = column_identifier
        
    def main(self):
        # print("DEBUG: vec_expr.main called")
        if self.vec_expr_brac:
            self.vec_expr_brac.ppssa_ctx = self.ppssa_ctx
            if not self.vec_expr_brac.autocomplete(): return False
            self.output = self.vec_expr_brac.output
            if hasattr(self.vec_expr_brac, 'raw_column_name'): self.raw_column_name = self.vec_expr_brac.raw_column_name
            self.ppssa_ctx = self.vec_expr_brac.ppssa_ctx
        elif self.column_identifier:
            self.column_identifier.ppssa_ctx = self.ppssa_ctx
            if not self.column_identifier.autocomplete(): return False
            self.output = self.column_identifier.output
            if hasattr(self.column_identifier, 'raw_column_name'): self.raw_column_name = self.column_identifier.raw_column_name
            self.ppssa_ctx = self.column_identifier.ppssa_ctx
        return True
        
    def generate(self): pass

class vec_expr_brac(BaseNode) : 
  def __init__(self, compile_ctx=None, parent:Union[Any,None]=None
    , vec_expr_seq:Union['vec_expr_seq',None]=None ): 
    super().__init__(compile_ctx, parent)
    self.vec_expr_seq = vec_expr_seq

  def main(self):
      # print("DEBUG: vec_expr_brac.main called")
      if self.vec_expr_seq:
          self.vec_expr_seq.ppssa_ctx = self.ppssa_ctx
          if not self.vec_expr_seq.autocomplete(): return False
          self.output = self.vec_expr_seq.output
          self.ppssa_ctx = self.vec_expr_seq.ppssa_ctx
      return True

  def generate(self):
    pass

class vec_expr_seq(BaseNode) : 
  def __init__(self, compile_ctx=None, parent:Union[Any,None]=None
    , num_expr:Union[list['num_expr'],None]=None): 
    super().__init__(compile_ctx, parent)
    self.num_expr = num_expr

  def main(self):
    # 1. Compile Children
    outputs = []
    outputs = []
    if self.num_expr:
        items = self.num_expr if isinstance(self.num_expr, list) else [self.num_expr]
        
        # Capture the dataframe variable from the current context
        # This is crucial so that each item (column) is loaded from the DATAFRAME,
        # not from the result of the previous item.
        base_var = self.ppssa_ctx.current_var_name if self.ppssa_ctx else None
        
        for item in items:
             # Restore context to base variable
             if base_var and self.ppssa_ctx:
                 self.ppssa_ctx.current_var_name = base_var
                 
             item.ppssa_ctx = self.ppssa_ctx
             if not item.autocomplete(): return False
             self.ppssa_ctx = item.ppssa_ctx
             outputs.append(item.output)
             
    # 2. Generate SSA Op: Stack/Cat
    # We want to create a vector from these scalar/column inputs.
    # Inputs are usually (N, 1).
    # Result should be (N, 1, C) where C = len(outputs).
    
    # We can use a custom op 'vector_stack' or reuse 'my_concat' and reshape.
    # Let's use 'my_concat_v2' which takes list of tensors and dim.
    
    target = f"vec_{self.compile_ctx.get_unique_id()}" if hasattr(self.compile_ctx, 'get_unique_id') else "vec_op"
    
    # We will pass the list of output variables to the op
    # The op name in SSA will be 'vector_construction'
    
    # Debug inputs
    # print(f"DEBUG VECTOR SEQ INPUTS: {len(outputs)} items: {outputs}")
    
    self.ppssa_ctx = self.ppssa_ctx.add_op(target_var=target, func_name="my_vector_stack", args=outputs)
    # print(f"DEBUG VECTOR SEQ: Generated {target} with inputs {outputs}")
    self.output = target
    return True

  def generate(self):
    pass

class generic_expr_brac(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , generic_expr_seq:Union['generic_expr_seq',None]=None ): 
    super().__init__(compile_ctx, parent)
    self.generic_expr_seq = generic_expr_seq
  def main(self):
    raise NotImplementedError("main() must be implemented for generic_expr_brac class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for generic_expr_brac class")

class generic_expr_seq(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , generic_expr:Union[list[generic_expr],None]=None): 
    super().__init__(compile_ctx, parent)
    self.generic_expr = generic_expr
  def main(self):
    raise NotImplementedError("main() must be implemented for generic_expr_seq class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for generic_expr_seq class")
class num_expr(PipeNode) : pass

class num_expr_brac(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , num_expr:Union[num_expr,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.num_expr = num_expr
  def main(self):
    raise NotImplementedError("main() must be implemented for num_expr_brac class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for num_expr_brac class")
class int_expr(PipeNode) : pass
class float_expr(PipeNode) : pass
class number_literal(PipeNode) : pass
class int_literal(PipeNode) : pass
class float_literal(PipeNode) : pass
class placeholder_name(PipeNode) : pass
class typecast_to_int_expr(PipeNode) : pass

class long_typecast_to_int_expr(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , generic_expr:Union[generic_expr,None]=None , cast_int_declaration:Union[cast_int_declaration,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.generic_expr = generic_expr
    self.cast_int_declaration = cast_int_declaration
  def main(self):
    raise NotImplementedError("main() must be implemented for long_typecast_to_int_expr class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for long_typecast_to_int_expr class")

class short_typecast_to_int_expr(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , generic_expr:Union[generic_expr,None]=None , cast_int_declaration:Union[cast_int_declaration,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.generic_expr = generic_expr
    self.cast_int_declaration = cast_int_declaration
  def main(self):
    raise NotImplementedError("main() must be implemented for short_typecast_to_int_expr class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for short_typecast_to_int_expr class")
class cast_int_declaration(PipeNode) : pass
class cast_int_declaration_default_placeholder(PipeNode) : pass

class cast_int_declaration_custom_placeholder(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , placeholder_name:Union[placeholder_name,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.placeholder_name = placeholder_name
  def main(self):
    raise NotImplementedError("main() must be implemented for cast_int_declaration_custom_placeholder class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for cast_int_declaration_custom_placeholder class")
class typecast_to_float_expr(PipeNode) : pass

class long_typecast_to_float_expr(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , generic_expr:Union[generic_expr,None]=None , cast_float_declaration:Union[cast_float_declaration,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.generic_expr = generic_expr
    self.cast_float_declaration = cast_float_declaration
  def main(self):
    raise NotImplementedError("main() must be implemented for long_typecast_to_float_expr class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for long_typecast_to_float_expr class")

class short_typecast_to_float_expr(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , generic_expr:Union[generic_expr,None]=None , cast_float_declaration:Union[cast_float_declaration,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.generic_expr = generic_expr
    self.cast_float_declaration = cast_float_declaration
  def main(self):
    raise NotImplementedError("main() must be implemented for short_typecast_to_float_expr class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for short_typecast_to_float_expr class")
class cast_float_declaration(PipeNode) : pass
class cast_float_declaration_default_placeholder(PipeNode) : pass

class cast_float_declaration_custom_placeholder(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , placeholder_name:Union[placeholder_name,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.placeholder_name = placeholder_name
  def main(self):
    raise NotImplementedError("main() must be implemented for cast_float_declaration_custom_placeholder class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for cast_float_declaration_custom_placeholder class")
class arithmatic_expr(PipeNode) : pass

class case_expr(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , case_when_clause:Union[case_when_clause,None]=None , case_default_clause:Union[case_default_clause,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.case_when_clause = case_when_clause
    self.case_default_clause = case_default_clause
  def main(self):
    # 1. Compile Children
    if self.case_when_clause:
        self.case_when_clause.ppssa_ctx = self.ppssa_ctx
        if not self.case_when_clause.autocomplete(): return False
        self.ppssa_ctx = self.case_when_clause.ppssa_ctx
        self.output = self.case_when_clause.output
    if self.case_default_clause:
        self.case_default_clause.ppssa_ctx = self.ppssa_ctx
        if not self.case_default_clause.autocomplete(): return False
        self.ppssa_ctx = self.case_default_clause.ppssa_ctx
        self.output = self.case_default_clause.output
    return True
  def generate(self):
    pass
class case_default_clause(PipeNode) : pass

class case_default_expr(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , generic_expr:Union[generic_expr,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.generic_expr = generic_expr
  def main(self):
    raise NotImplementedError("main() must be implemented for case_default_expr class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for case_default_expr class")

class case_when_clause(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , case_when_expr:Union[list[case_when_expr],None]=None): 
    super().__init__(compile_ctx, parent)
    self.case_when_expr = case_when_expr
  def main(self):
    raise NotImplementedError("main() must be implemented for case_when_clause class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for case_when_clause class")

class case_when_expr(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , logic_expr:Union['logic_expr',None]=None , generic_expr:Union['generic_expr',None]=None , ternary_v0_else_clause:Union['ternary_v0_else_clause',None]=None ): 
    super().__init__(compile_ctx, parent)
    self.logic_expr = logic_expr
    self.generic_expr = generic_expr
    self.ternary_v0_else_clause = ternary_v0_else_clause
  def main(self):
    raise NotImplementedError("main() must be implemented for ternary_v0 class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for ternary_v0 class")
class ternary_v0_else_clause(PipeNode) : pass

class ternary_v0_else_expr(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , generic_expr:Union[generic_expr,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.generic_expr = generic_expr
  def main(self):
    raise NotImplementedError("main() must be implemented for ternary_v0_else_expr class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for ternary_v0_else_expr class")

class ternary_v1(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , generic_expr:Union[generic_expr,None]=None , if_expr:Union[if_expr,None]=None , else_clause:Union[else_clause,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.generic_expr = generic_expr
    self.if_expr = if_expr
    self.else_clause = else_clause
  def main(self):
    raise NotImplementedError("main() must be implemented for ternary_v1 class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for ternary_v1 class")

class ternary_v2(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , if_expr:Union[if_expr,None]=None , generic_expr:Union[generic_expr,None]=None , else_clause:Union[else_clause,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.if_expr = if_expr
    self.generic_expr = generic_expr
    self.else_clause = else_clause
  def main(self):
    raise NotImplementedError("main() must be implemented for ternary_v2 class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for ternary_v2 class")

class ternary_v3(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , if_expr:Union[if_expr,None]=None , generic_expr:Union[generic_expr,None]=None , else_clause:Union[else_clause,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.if_expr = if_expr
    self.generic_expr = generic_expr
    self.else_clause = else_clause
  def main(self):
    raise NotImplementedError("main() must be implemented for ternary_v3 class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for ternary_v3 class")

class if_expr(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , logic_expr:Union[logic_expr,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.logic_expr = logic_expr
  def main(self):
    raise NotImplementedError("main() must be implemented for if_expr class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for if_expr class")
class else_clause(PipeNode) : pass

class else_expr(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , generic_expr:Union[generic_expr,None]=None, column_identifier:Union[column_identifier,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.generic_expr = generic_expr
    self.column_identifier = column_identifier
      
  def main(self):
      if self.generic_expr:
          self.generic_expr.ppssa_ctx = self.ppssa_ctx
          if not self.generic_expr.autocomplete(): return False
          self.output = self.generic_expr.output
          return True
      elif self.column_identifier:
          self.column_identifier.ppssa_ctx = self.ppssa_ctx
          if not self.column_identifier.autocomplete(): return False
          self.output = self.column_identifier.output
          # Propagate raw name
          if hasattr(self.column_identifier, 'raw_column_name'):
              self.raw_column_name = self.column_identifier.raw_column_name
          return True
      return True

  def generate(self):
    pass
class lv0_num_op(PipeNode) : pass

class lv0_expr_literal_literal(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , num_arg1:Union[num_arg1,None]=None , LV0_OPERATOR:Union[LV0_OPERATOR,None]=None , num_arg2:Union[num_arg2,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.num_arg1 = num_arg1
    self.LV0_OPERATOR = LV0_OPERATOR
    self.num_arg2 = num_arg2
  def main(self):
    raise NotImplementedError("main() must be implemented for lv0_expr_literal_literal class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for lv0_expr_literal_literal class")

class lv0_expr_literal_lv12(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , num_arg1:Union[num_arg1,None]=None , LV0_OPERATOR:Union[LV0_OPERATOR,None]=None , lv12_num_op:Union[lv12_num_op,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.num_arg1 = num_arg1
    self.LV0_OPERATOR = LV0_OPERATOR
    self.lv12_num_op = lv12_num_op
  def main(self):
    raise NotImplementedError("main() must be implemented for lv0_expr_literal_lv12 class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for lv0_expr_literal_lv12 class")

class lv0_expr_lv12_literal(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , lv12_num_op:Union[lv12_num_op,None]=None , LV0_OPERATOR:Union[LV0_OPERATOR,None]=None , num_arg2:Union[num_arg2,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.lv12_num_op = lv12_num_op
    self.LV0_OPERATOR = LV0_OPERATOR
    self.num_arg2 = num_arg2
  def main(self):
    raise NotImplementedError("main() must be implemented for lv0_expr_lv12_literal class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for lv0_expr_lv12_literal class")

class lv0_expr_lv12_lv12(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , lv12_num_op1:Union[lv12_num_op1,None]=None , LV0_OPERATOR:Union[LV0_OPERATOR,None]=None , lv12_num_op2:Union[lv12_num_op2,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.lv12_num_op1 = lv12_num_op1
    self.LV0_OPERATOR = LV0_OPERATOR
    self.lv12_num_op2 = lv12_num_op2
  def main(self):
    raise NotImplementedError("main() must be implemented for lv0_expr_lv12_lv12 class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for lv0_expr_lv12_lv12 class")
class lv1_num_op(PipeNode) : pass

class lv1_expr_literal_literal(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , num_arg1:Union[num_arg1,None]=None , LV1_OPERATOR:Union[LV1_OPERATOR,None]=None , num_arg2:Union[num_arg2,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.num_arg1 = num_arg1
    self.LV1_OPERATOR = LV1_OPERATOR
    self.num_arg2 = num_arg2
  def main(self):
    raise NotImplementedError("main() must be implemented for lv1_expr_literal_literal class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for lv1_expr_literal_literal class")

class lv1_expr_literal_lv01(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , num_arg1:Union[num_arg1,None]=None , LV1_OPERATOR:Union[LV1_OPERATOR,None]=None , lv01_num_op:Union[lv01_num_op,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.num_arg1 = num_arg1
    self.LV1_OPERATOR = LV1_OPERATOR
    self.lv01_num_op = lv01_num_op
  def main(self):
    raise NotImplementedError("main() must be implemented for lv1_expr_literal_lv01 class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for lv1_expr_literal_lv01 class")

class lv1_expr_lv01_literal(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , lv01_num_op:Union[lv01_num_op,None]=None , LV1_OPERATOR:Union[LV1_OPERATOR,None]=None , num_arg2:Union[num_arg2,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.lv01_num_op = lv01_num_op
    self.LV1_OPERATOR = LV1_OPERATOR
    self.num_arg2 = num_arg2
  def main(self):
    raise NotImplementedError("main() must be implemented for lv1_expr_lv01_literal class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for lv1_expr_lv01_literal class")

class lv1_expr_lv01_lv01(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , lv01_num_op1:Union[lv01_num_op1,None]=None , LV1_OPERATOR:Union[LV1_OPERATOR,None]=None , lv01_num_op2:Union[lv01_num_op2,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.lv01_num_op1 = lv01_num_op1
    self.LV1_OPERATOR = LV1_OPERATOR
    self.lv01_num_op2 = lv01_num_op2
  def main(self):
    raise NotImplementedError("main() must be implemented for lv1_expr_lv01_lv01 class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for lv1_expr_lv01_lv01 class")

class lv1_expr_literal_lv2(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , num_arg1:Union[num_arg1,None]=None , LV1_OPERATOR:Union[LV1_OPERATOR,None]=None , lv2_num_op:Union[lv2_num_op,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.num_arg1 = num_arg1
    self.LV1_OPERATOR = LV1_OPERATOR
    self.lv2_num_op = lv2_num_op
  def main(self):
    raise NotImplementedError("main() must be implemented for lv1_expr_literal_lv2 class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for lv1_expr_literal_lv2 class")

class lv1_expr_lv2_literal(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , lv2_num_op:Union[lv2_num_op,None]=None , LV1_OPERATOR:Union[LV1_OPERATOR,None]=None , num_arg2:Union[num_arg2,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.lv2_num_op = lv2_num_op
    self.LV1_OPERATOR = LV1_OPERATOR
    self.num_arg2 = num_arg2
  def main(self):
    raise NotImplementedError("main() must be implemented for lv1_expr_lv2_literal class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for lv1_expr_lv2_literal class")

class lv1_expr_lv2_lv2(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , lv2_num_op1:Union[lv2_num_op1,None]=None , LV1_OPERATOR:Union[LV1_OPERATOR,None]=None , lv2_num_op2:Union[lv2_num_op2,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.lv2_num_op1 = lv2_num_op1
    self.LV1_OPERATOR = LV1_OPERATOR
    self.lv2_num_op2 = lv2_num_op2
  def main(self):
    raise NotImplementedError("main() must be implemented for lv1_expr_lv2_lv2 class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for lv1_expr_lv2_lv2 class")
class lv2_num_op(PipeNode) : pass

class lv0_num_op_brac(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , lv0_num_op:Union[lv0_num_op,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.lv0_num_op = lv0_num_op
  def main(self):
    raise NotImplementedError("main() must be implemented for lv0_num_op_brac class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for lv0_num_op_brac class")

class lv1_num_op_brac(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , lv1_num_op:Union[lv1_num_op,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.lv1_num_op = lv1_num_op
  def main(self):
    raise NotImplementedError("main() must be implemented for lv1_num_op_brac class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for lv1_num_op_brac class")

class lv2_num_op_brac(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , lv2_num_op:Union[lv2_num_op,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.lv2_num_op = lv2_num_op
  def main(self):
      if self.lv2_num_op:
          self.lv2_num_op.ppssa_ctx = self.ppssa_ctx
          if not self.lv2_num_op.autocomplete(): return False
          self.output = f"({self.lv2_num_op.output})"
      return True
  def generate(self):
      if self.lv2_num_op:
          self.lv2_num_op.generate()
          self.output = f"({self.lv2_num_op.output})"

class lv2_expr_literal_literal(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , num_arg1:Union[num_arg1,None]=None , LV2_OPERATOR:Union[LV2_OPERATOR,None]=None , num_arg2:Union[num_arg2,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.num_arg1 = num_arg1
    self.LV2_OPERATOR = LV2_OPERATOR
    self.num_arg2 = num_arg2
  def main(self):
      if self.num_arg1:
          self.num_arg1.ppssa_ctx = self.ppssa_ctx
          if not self.num_arg1.autocomplete(): return False
      if self.num_arg2:
          self.num_arg2.ppssa_ctx = self.ppssa_ctx
          if not self.num_arg2.autocomplete(): return False
      self.output = f"{self.num_arg1.output} {self.LV2_OPERATOR} {self.num_arg2.output}"
      return True
  def generate(self):
      if self.num_arg1: self.num_arg1.generate()
      if self.num_arg2: self.num_arg2.generate()
      self.output = f"{self.num_arg1.output} {self.LV2_OPERATOR} {self.num_arg2.output}"

class lv2_expr_literal_lv012(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , num_arg1:Union[num_arg1,None]=None , LV2_OPERATOR:Union[LV2_OPERATOR,None]=None , lv012_num_op:Union[lv012_num_op,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.num_arg1 = num_arg1
    self.LV2_OPERATOR = LV2_OPERATOR
    self.lv012_num_op = lv012_num_op
  def main(self):
    raise NotImplementedError("main() must be implemented for lv2_expr_literal_lv012 class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for lv2_expr_literal_lv012 class")

class lv2_expr_lv012_literal(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , lv012_num_op:Union[lv012_num_op,None]=None , LV2_OPERATOR:Union[LV2_OPERATOR,None]=None , num_arg2:Union[num_arg2,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.lv012_num_op = lv012_num_op
    self.LV2_OPERATOR = LV2_OPERATOR
    self.num_arg2 = num_arg2
  def main(self):
    raise NotImplementedError("main() must be implemented for lv2_expr_lv012_literal class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for lv2_expr_lv012_literal class")

class lv2_expr_lv012_lv012(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , lv012_num_op1:Union[lv012_num_op1,None]=None , LV2_OPERATOR:Union[LV2_OPERATOR,None]=None , lv012_num_op2:Union[lv012_num_op2,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.lv012_num_op1 = lv012_num_op1
    self.LV2_OPERATOR = LV2_OPERATOR
    self.lv012_num_op2 = lv012_num_op2
  def main(self):
    raise NotImplementedError("main() must be implemented for lv2_expr_lv012_lv012 class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for lv2_expr_lv012_lv012 class")

class lv2_expr_lv2_lv2(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , lv2_num_op1:Union[lv2_num_op1,None]=None , LV2_OPERATOR:Union[LV2_OPERATOR,None]=None , lv2_num_op2:Union[lv2_num_op2,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.lv2_num_op1 = lv2_num_op1
    self.LV2_OPERATOR = LV2_OPERATOR
    self.lv2_num_op2 = lv2_num_op2
  def main(self):
    raise NotImplementedError("main() must be implemented for lv2_expr_lv2_lv2 class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for lv2_expr_lv2_lv2 class")
class lv01_num_op(PipeNode) : pass
class lv12_num_op(PipeNode) : pass
class lv012_num_op(PipeNode) : pass
class num_arg(PipeNode) : pass
class num_arg1(PipeNode) : pass
class num_arg2(PipeNode) : pass
class lv12_num_op1(PipeNode) : pass
class lv12_num_op2(PipeNode) : pass
class lv01_num_op1(PipeNode) : pass
class lv01_num_op2(PipeNode) : pass
class lv2_num_op1(PipeNode) : pass
class lv2_num_op2(PipeNode) : pass
class lv012_num_op1(PipeNode) : pass
class lv012_num_op2(PipeNode) : pass

class struct_construction(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , columns:Union[Any,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.columns = columns
  def main(self):
    self.columns.ppssa_ctx = self.ppssa_ctx
    if not self.columns.autocomplete(): return False
    self.output = self.columns.output
    return True
  def generate(self):
    self.columns.generate()
    self.output = f"struct({self.columns.output})"

class map_construction(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , map_entries_opt:Union[map_entries_opt,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.map_entries_opt = map_entries_opt
  def main(self):
      if self.map_entries_opt:
          self.map_entries_opt.ppssa_ctx = self.ppssa_ctx
          if not self.map_entries_opt.autocomplete(): return False
          self.output = self.map_entries_opt.output
      else:
          self.output = {}
      return True

  def generate(self):
      if self.map_entries_opt:
          self.map_entries_opt.generate()
          self.output = f"{{ {self.map_entries_opt.output} }}"
      else:
          self.output = "{}"
class map_entries_opt(PipeNode) : pass

class map_entries(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , map_entry:Union[list[map_entry],None]=None): 
    super().__init__(compile_ctx, parent)
    self.map_entry = map_entry
  def main(self):
      self.output = {}
      if self.map_entry:
          entries = self.map_entry if isinstance(self.map_entry, list) else [self.map_entry]
          for entry in entries:
              entry.ppssa_ctx = self.ppssa_ctx
              if not entry.autocomplete(): return False
              k, v = entry.output
              self.output[k] = v
      return True

  def generate(self):
      entries_out = []
      if self.map_entry:
          entries = self.map_entry if isinstance(self.map_entry, list) else [self.map_entry]
          for entry in entries:
              entry.generate()
              entries_out.append(entry.output)
      self.output = ", ".join(entries_out)

class map_entry(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , map_key:Union[map_key,None]=None , simple_value:Union[simple_value,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.map_key = map_key
    self.simple_value = simple_value
  def main(self):
      self.map_key.ppssa_ctx = self.ppssa_ctx
      if not self.map_key.autocomplete(): return False
      
      self.simple_value.ppssa_ctx = self.ppssa_ctx
      if not self.simple_value.autocomplete(): return False
      
      self.output = (self.map_key.output, self.simple_value.output)
      return True

  def generate(self):
      self.map_key.generate()
      self.simple_value.generate()
      self.output = f"'{self.map_key.output}': {self.simple_value.output}"
class map_key(PipeNode) : pass
class simple_value(PipeNode) : pass
class bool_literal(PipeNode) : pass
class str_expr(PipeNode) : pass
class typecast_to_str_expr(PipeNode) : pass

class long_typecast_to_str_expr(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , generic_expr:Union[generic_expr,None]=None , cast_string_declaration:Union[cast_string_declaration,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.generic_expr = generic_expr
    self.cast_string_declaration = cast_string_declaration
  def main(self):
    raise NotImplementedError("main() must be implemented for long_typecast_to_str_expr class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for long_typecast_to_str_expr class")

class short_typecast_to_str_expr(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , generic_expr:Union[generic_expr,None]=None , cast_string_declaration:Union[cast_string_declaration,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.generic_expr = generic_expr
    self.cast_string_declaration = cast_string_declaration
  def main(self):
    raise NotImplementedError("main() must be implemented for short_typecast_to_str_expr class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for short_typecast_to_str_expr class")
class cast_string_declaration(PipeNode) : pass
class cast_string_declaration_default_placeholder(PipeNode) : pass

class cast_string_declaration_custom_placeholder(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , placeholder_name:Union[placeholder_name,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.placeholder_name = placeholder_name
  def main(self):
    raise NotImplementedError("main() must be implemented for cast_string_declaration_custom_placeholder class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for cast_string_declaration_custom_placeholder class")

class typecast_to_struct_expr(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , generic_expr:Union[Any,None]=None , cast_struct_declaration:Union[Any,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.generic_expr = generic_expr
    self.cast_struct_declaration = cast_struct_declaration
  def main(self):
    self.generic_expr.ppssa_ctx = self.ppssa_ctx
    if not self.generic_expr.autocomplete(): return False
    self.cast_struct_declaration.ppssa_ctx = self.ppssa_ctx
    if not self.cast_struct_declaration.autocomplete(): return False
    self.output = {"expr": self.generic_expr.output, "struct_decl": self.cast_struct_declaration.output}
    return True
  def generate(self):
    self.generic_expr.generate()
    self.cast_struct_declaration.generate()
    self.output = f"cast({self.generic_expr.output} as struct({self.cast_struct_declaration.output}))"

class cast_struct_declaration(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , struct_field_seq:Union[Any,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.struct_field_seq = struct_field_seq
  def main(self):
    self.struct_field_seq.ppssa_ctx = self.ppssa_ctx
    if not self.struct_field_seq.autocomplete(): return False
    self.output = self.struct_field_seq.output
    return True
  def generate(self):
    self.struct_field_seq.generate()
    self.output = self.struct_field_seq.output

class struct_field_seq(BaseNode):
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , struct_field:Union[list[Any],None]=None):
    super().__init__(compile_ctx, parent)
    self.struct_field = struct_field if isinstance(struct_field, list) else [struct_field] if struct_field else []
  def main(self):
    out = []
    for item in self.struct_field:
      item.ppssa_ctx = self.ppssa_ctx
      if not item.autocomplete(): return False
      out.append(item.output)
    self.output = out
    return True
  def generate(self):
    out = []
    for item in self.struct_field:
      item.generate()
      out.append(item.output)
    self.output = out

class struct_field(BaseNode):
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , column_identifier:Union[Any,None]=None
    , int_literal:Union[Any,None]=None):
    super().__init__(compile_ctx, parent)
    self.column_identifier = column_identifier
    self.int_literal = int_literal
  def main(self):
    self.column_identifier.ppssa_ctx = self.ppssa_ctx
    if not self.column_identifier.autocomplete(): return False
    self.int_literal.ppssa_ctx = self.ppssa_ctx
    if not self.int_literal.autocomplete(): return False
    self.output = {"name": self.column_identifier.output, "size": self.int_literal.output}
    return True
  def generate(self):
    self.column_identifier.generate()
    self.int_literal.generate()
    self.output = {"name": self.column_identifier.output, "size": self.int_literal.output}

class column_identifier_seq(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , column_identifier:Union[list[column_identifier],None]=None): 
    super().__init__(compile_ctx, parent)
    self.column_identifier = column_identifier
  def main(self):
    raise NotImplementedError("main() must be implemented for column_identifier_seq class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for column_identifier_seq class")
class str_literal(PipeNode) : pass
class single_quote_str_literal(PipeNode) : pass
class triple_quote_str_literal(PipeNode) : pass

class format_str_expr(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , str_literal:Union[str_literal,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.str_literal = str_literal
  def main(self):
    raise NotImplementedError("main() must be implemented for format_str_expr class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for format_str_expr class")

class raw_str_expr(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , str_literal:Union[str_literal,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.str_literal = str_literal
  def main(self):
    raise NotImplementedError("main() must be implemented for raw_str_expr class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for raw_str_expr class")

class byte_str_expr(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , str_literal:Union[str_literal,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.str_literal = str_literal
  def main(self):
    raise NotImplementedError("main() must be implemented for byte_str_expr class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for byte_str_expr class")

class str_concat_expr(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , str_expr1:Union[str_expr1,None]=None , str_expr2:Union[str_expr2,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.str_expr1 = str_expr1
    self.str_expr2 = str_expr2
  def main(self):
    raise NotImplementedError("main() must be implemented for str_concat_expr class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for str_concat_expr class")

class str_expr_brac(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , str_expr:Union[str_expr,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.str_expr = str_expr
  def main(self):
    raise NotImplementedError("main() must be implemented for str_expr_brac class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for str_expr_brac class")
class logic_expr(PipeNode) : pass
class typecast_to_bool_expr(PipeNode) : pass

class long_typecast_to_bool_expr(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , generic_expr:Union[generic_expr,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.generic_expr = generic_expr
  def main(self):
    raise NotImplementedError("main() must be implemented for long_typecast_to_bool_expr class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for long_typecast_to_bool_expr class")

class short_typecast_to_bool_expr(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , generic_expr:Union[generic_expr,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.generic_expr = generic_expr
  def main(self):
    raise NotImplementedError("main() must be implemented for short_typecast_to_bool_expr class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for short_typecast_to_bool_expr class")
class cast_bool_declaration(PipeNode) : pass
class cast_bool_declaration_default_placeholder(PipeNode) : pass

class cast_bool_declaration_custom_placeholder(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , placeholder_name:Union[placeholder_name,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.placeholder_name = placeholder_name
  def main(self):
    raise NotImplementedError("main() must be implemented for cast_bool_declaration_custom_placeholder class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for cast_bool_declaration_custom_placeholder class")

class logic_expr_brac(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , logic_expr:Union[logic_expr,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.logic_expr = logic_expr
  def main(self):
    raise NotImplementedError("main() must be implemented for logic_expr_brac class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for logic_expr_brac class")
class bool_logic_expr(PipeNode) : pass
class bool_cmp_expr(PipeNode) : pass
class num_cmp_expr(PipeNode) : pass
class str_cmp_expr(PipeNode) : pass
class fuzzy_logic_expr(PipeNode) : pass

class fuzzy_logic_expr_brac(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , fuzzy_logic_expr:Union[fuzzy_logic_expr,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.fuzzy_logic_expr = fuzzy_logic_expr
  def main(self):
    raise NotImplementedError("main() must be implemented for fuzzy_logic_expr_brac class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for fuzzy_logic_expr_brac class")

class llm_str_match_expr(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , llm_str_cmp_clause:Union[llm_str_cmp_clause,None]=None , llm_ctx_clause:Union[llm_ctx_clause,None]=None , llm_ctx_soft_treshold_clause:Union[llm_ctx_soft_treshold_clause,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.llm_str_cmp_clause = llm_str_cmp_clause
    self.llm_ctx_clause = llm_ctx_clause
    self.llm_ctx_soft_treshold_clause = llm_ctx_soft_treshold_clause
  def main(self):
    raise NotImplementedError("main() must be implemented for llm_str_match_expr class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for llm_str_match_expr class")
class llm_str_cmp_clause(PipeNode) : pass
class llm_str_cmp_expr_compound(PipeNode) : pass

class llm_str_cmp_expr_simple(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , str_expr1:Union[str_expr1,None]=None , str_expr2:Union[str_expr2,None]=None , llm_str_match_weight_clause:Union[llm_str_match_weight_clause,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.str_expr1 = str_expr1
    self.str_expr2 = str_expr2
    self.llm_str_match_weight_clause = llm_str_match_weight_clause
  def main(self):
    raise NotImplementedError("main() must be implemented for llm_str_cmp_expr_simple class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for llm_str_cmp_expr_simple class")

class llm_negation_str_cmp_expr(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , llm_str_cmp_clause:Union[llm_str_cmp_clause,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.llm_str_cmp_clause = llm_str_cmp_clause
  def main(self):
    raise NotImplementedError("main() must be implemented for llm_negation_str_cmp_expr class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for llm_negation_str_cmp_expr class")

class llm_binary_str_cmp_expr(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , llm_str_cmp_clause1:Union[llm_str_cmp_clause1,None]=None , llm_fuzzy_operator:Union[llm_fuzzy_operator,None]=None , llm_str_cmp_clause2:Union[llm_str_cmp_clause2,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.llm_str_cmp_clause1 = llm_str_cmp_clause1
    self.llm_fuzzy_operator = llm_fuzzy_operator
    self.llm_str_cmp_clause2 = llm_str_cmp_clause2
  def main(self):
    raise NotImplementedError("main() must be implemented for llm_binary_str_cmp_expr class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for llm_binary_str_cmp_expr class")
class llm_fuzzy_operator(PipeNode) : pass
class llm_str_match_weight_clause(PipeNode) : pass
class llm_ctx_clause(PipeNode) : pass

class llm_str_match_weight_expr(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , llm_weight:Union[llm_weight,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.llm_weight = llm_weight
  def main(self):
    raise NotImplementedError("main() must be implemented for llm_str_match_weight_expr class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for llm_str_match_weight_expr class")
class llm_weight(PipeNode) : pass

class llm_ctx_expr(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , llm_ctx_language_clause:Union[llm_ctx_language_clause,None]=None , llm_ctx_context_clause:Union[llm_ctx_context_clause,None]=None , llm_ctx_model_clause:Union[llm_ctx_model_clause,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.llm_ctx_language_clause = llm_ctx_language_clause
    self.llm_ctx_context_clause = llm_ctx_context_clause
    self.llm_ctx_model_clause = llm_ctx_model_clause
  def main(self):
    raise NotImplementedError("main() must be implemented for llm_ctx_expr class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for llm_ctx_expr class")
class llm_ctx_language_clause(PipeNode) : pass
class llm_ctx_context_clause(PipeNode) : pass
class llm_ctx_model_clause(PipeNode) : pass

class llm_ctx_language_expr(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , str_expr:Union[str_expr,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.str_expr = str_expr
  def main(self):
    raise NotImplementedError("main() must be implemented for llm_ctx_language_expr class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for llm_ctx_language_expr class")

class llm_ctx_context_expr(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , str_expr:Union[str_expr,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.str_expr = str_expr
  def main(self):
    raise NotImplementedError("main() must be implemented for llm_ctx_context_expr class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for llm_ctx_context_expr class")

class llm_ctx_model_expr(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , str_expr:Union[str_expr,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.str_expr = str_expr
  def main(self):
    raise NotImplementedError("main() must be implemented for llm_ctx_model_expr class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for llm_ctx_model_expr class")
class llm_ctx_treshold_clause(PipeNode) : pass
class llm_ctx_hard_treshold_clause(PipeNode) : pass
class llm_ctx_soft_treshold_clause(PipeNode) : pass

class llm_ctx_hard_treshold_expr(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , function_arg_value:Union[function_arg_value,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.function_arg_value = function_arg_value
  def main(self):
    raise NotImplementedError("main() must be implemented for llm_ctx_hard_treshold_expr class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for llm_ctx_hard_treshold_expr class")

class llm_ctx_soft_treshold_expr(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , function_arg_value:Union[function_arg_value,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.function_arg_value = function_arg_value
  def main(self):
    raise NotImplementedError("main() must be implemented for llm_ctx_soft_treshold_expr class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for llm_ctx_soft_treshold_expr class")
class llm_str_cmp_clause1(PipeNode) : pass
class llm_str_cmp_clause2(PipeNode) : pass

class str_like_expr(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , function_arg1:Union[function_arg1,None]=None , function_arg2:Union[function_arg2,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.function_arg1 = function_arg1
    self.function_arg2 = function_arg2
  def main(self):
    raise NotImplementedError("main() must be implemented for str_like_expr class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for str_like_expr class")

class datetime_around_expr(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , function_arg1:Union[function_arg1,None]=None , crontab_str_expr_quoted:Union[crontab_str_expr_quoted,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.function_arg1 = function_arg1
    self.crontab_str_expr_quoted = crontab_str_expr_quoted
  def main(self):
    raise NotImplementedError("main() must be implemented for datetime_around_expr class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for datetime_around_expr class")
class function_arg1(PipeNode) : pass
class function_arg2(PipeNode) : pass

class crontab_str_expr(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , crontab_minute:Union[crontab_minute,None]=None , crontab_hour:Union[crontab_hour,None]=None , crontab_day_of_month:Union[crontab_day_of_month,None]=None , crontab_month:Union[crontab_month,None]=None , crontab_day_of_week:Union[crontab_day_of_week,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.crontab_minute = crontab_minute
    self.crontab_hour = crontab_hour
    self.crontab_day_of_month = crontab_day_of_month
    self.crontab_month = crontab_month
    self.crontab_day_of_week = crontab_day_of_week
  def main(self):
    raise NotImplementedError("main() must be implemented for crontab_str_expr class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for crontab_str_expr class")
class crontab_str_expr_quoted(PipeNode) : pass
class crontab_str_expr_basic(PipeNode) : pass

class crontab_str_expr_single_quote(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , single_quote_open:Union[single_quote_open,None]=None , crontab_str_expr:Union[crontab_str_expr,None]=None , single_quote_close:Union[single_quote_close,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.single_quote_open = single_quote_open
    self.crontab_str_expr = crontab_str_expr
    self.single_quote_close = single_quote_close
  def main(self):
    raise NotImplementedError("main() must be implemented for crontab_str_expr_single_quote class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for crontab_str_expr_single_quote class")

class crontab_str_expr_triple_single_quote(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , triple_single_quote_open:Union[triple_single_quote_open,None]=None , crontab_str_expr:Union[crontab_str_expr,None]=None , triple_single_quote_close:Union[triple_single_quote_close,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.triple_single_quote_open = triple_single_quote_open
    self.crontab_str_expr = crontab_str_expr
    self.triple_single_quote_close = triple_single_quote_close
  def main(self):
    raise NotImplementedError("main() must be implemented for crontab_str_expr_triple_single_quote class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for crontab_str_expr_triple_single_quote class")

class crontab_str_expr_double_quote(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , double_quote_open:Union[double_quote_open,None]=None , crontab_str_expr:Union[crontab_str_expr,None]=None , double_quote_close:Union[double_quote_close,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.double_quote_open = double_quote_open
    self.crontab_str_expr = crontab_str_expr
    self.double_quote_close = double_quote_close
  def main(self):
    raise NotImplementedError("main() must be implemented for crontab_str_expr_double_quote class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for crontab_str_expr_double_quote class")

class crontab_str_expr_triple_double_quote(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , triple_double_quote_open:Union[triple_double_quote_open,None]=None , crontab_str_expr:Union[crontab_str_expr,None]=None , triple_double_quote_close:Union[triple_double_quote_close,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.triple_double_quote_open = triple_double_quote_open
    self.crontab_str_expr = crontab_str_expr
    self.triple_double_quote_close = triple_double_quote_close
  def main(self):
    raise NotImplementedError("main() must be implemented for crontab_str_expr_triple_double_quote class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for crontab_str_expr_triple_double_quote class")
class single_quote_open(PipeNode) : pass
class single_quote_close(PipeNode) : pass
class triple_single_quote_open(PipeNode) : pass
class triple_single_quote_close(PipeNode) : pass
class double_quote_open(PipeNode) : pass
class double_quote_close(PipeNode) : pass
class triple_double_quote_open(PipeNode) : pass
class triple_double_quote_close(PipeNode) : pass

class crontab_fstr_expr(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , crontab_str_expr_basic:Union[crontab_str_expr_basic,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.crontab_str_expr_basic = crontab_str_expr_basic
  def main(self):
    raise NotImplementedError("main() must be implemented for crontab_fstr_expr class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for crontab_fstr_expr class")
class crontab_minute(PipeNode) : pass
class crontab_hour(PipeNode) : pass
class crontab_day_of_month(PipeNode) : pass
class crontab_month(PipeNode) : pass
class crontab_day_of_week(PipeNode) : pass
class crontab_field(PipeNode) : pass
class crontab_single_value(PipeNode) : pass

class crontab_range_value(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , crontab_range_start:Union[crontab_range_start,None]=None , crontab_range_end:Union[crontab_range_end,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.crontab_range_start = crontab_range_start
    self.crontab_range_end = crontab_range_end
  def main(self):
    raise NotImplementedError("main() must be implemented for crontab_range_value class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for crontab_range_value class")
class crontab_value(PipeNode) : pass

class crontab_step_value(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , crontab_value:Union[crontab_value,None]=None , crontab_step:Union[crontab_step,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.crontab_value = crontab_value
    self.crontab_step = crontab_step
  def main(self):
    raise NotImplementedError("main() must be implemented for crontab_step_value class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for crontab_step_value class")

class crontab_value(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , crontab_field:Union[list[crontab_field],None]=None): 
    super().__init__(compile_ctx, parent)
    self.crontab_field = crontab_field
  def main(self):
    raise NotImplementedError("main() must be implemented for crontab_value class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for crontab_value class")
class crontab_wildcard(PipeNode) : pass
class crontab_range_start(PipeNode) : pass
class crontab_range_end(PipeNode) : pass
class crontab_step(PipeNode) : pass

class str_with_pattern_expr(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , function_arg1:Union[function_arg1,None]=None , function_arg2:Union[function_arg2,None]=None , regex_case_sensitivity_clause:Union[regex_case_sensitivity_clause,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.function_arg1 = function_arg1
    self.function_arg2 = function_arg2
    self.regex_case_sensitivity_clause = regex_case_sensitivity_clause
  def main(self):
    raise NotImplementedError("main() must be implemented for str_with_pattern_expr class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for str_with_pattern_expr class")
class regex_case_sensitivity_clause(PipeNode) : pass

class regex_case_sensitivity_expr(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , sensitivity_type:Union[sensitivity_type,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.sensitivity_type = sensitivity_type
  def main(self):
    raise NotImplementedError("main() must be implemented for regex_case_sensitivity_expr class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for regex_case_sensitivity_expr class")
class sensitivity_type(PipeNode) : pass
class in_expr(PipeNode) : pass

class in_num_expr(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , num_expr:Union[num_expr,None]=None , in_num_expr_argvs:Union[in_num_expr_argvs,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.num_expr = num_expr
    self.in_num_expr_argvs = in_num_expr_argvs
  def main(self):
    raise NotImplementedError("main() must be implemented for in_num_expr class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for in_num_expr class")

class in_num_expr_argvs(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , num_expr:Union[list[num_expr],None]=None): 
    super().__init__(compile_ctx, parent)
    self.num_expr = num_expr
  def main(self):
    raise NotImplementedError("main() must be implemented for in_num_expr_argvs class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for in_num_expr_argvs class")

class in_str_expr(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , str_expr:Union[str_expr,None]=None , in_str_expr_argvs:Union[in_str_expr_argvs,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.str_expr = str_expr
    self.in_str_expr_argvs = in_str_expr_argvs
  def main(self):
    raise NotImplementedError("main() must be implemented for in_str_expr class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for in_str_expr class")

class in_str_expr_argvs(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , str_expr:Union[list[str_expr],None]=None): 
    super().__init__(compile_ctx, parent)
    self.str_expr = str_expr
  def main(self):
    raise NotImplementedError("main() must be implemented for in_str_expr_argvs class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for in_str_expr_argvs class")

class bool_logic_expr_brac(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , bool_logic_expr:Union[bool_logic_expr,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.bool_logic_expr = bool_logic_expr
  def main(self):
    raise NotImplementedError("main() must be implemented for bool_logic_expr_brac class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for bool_logic_expr_brac class")
class bool_column_expr(PipeNode) : pass

class between_expr(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , num_expr_arg:Union[num_expr_arg,None]=None , num_expr_from:Union[num_expr_from,None]=None , num_expr_to:Union[num_expr_to,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.num_expr_arg = num_expr_arg
    self.num_expr_from = num_expr_from
    self.num_expr_to = num_expr_to
  def main(self):
    raise NotImplementedError("main() must be implemented for between_expr class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for between_expr class")
class num_expr_arg(PipeNode) : pass
class num_expr_from(PipeNode) : pass
class num_expr_to(PipeNode) : pass
class compound_bool_logic(PipeNode) : pass

class binary_bool_logic(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , bool_logic_expr1:Union[bool_logic_expr1,None]=None , bool_operator:Union[bool_operator,None]=None , bool_logic_expr2:Union[bool_logic_expr2,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.bool_logic_expr1 = bool_logic_expr1
    self.bool_operator = bool_operator
    self.bool_logic_expr2 = bool_logic_expr2
  def main(self):
    raise NotImplementedError("main() must be implemented for binary_bool_logic class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for binary_bool_logic class")

class negation_bool_logic(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , bool_logic_expr1:Union[bool_logic_expr1,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.bool_logic_expr1 = bool_logic_expr1
  def main(self):
    raise NotImplementedError("main() must be implemented for negation_bool_logic class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for negation_bool_logic class")
class bool_operator(PipeNode) : pass

class str_eq_expr(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , str_expr1:Union[str_expr1,None]=None , str_expr2:Union[str_expr2,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.str_expr1 = str_expr1
    self.str_expr2 = str_expr2
  def main(self):
    raise NotImplementedError("main() must be implemented for str_eq_expr class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for str_eq_expr class")

class str_neq_expr(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , str_expr1:Union[str_expr1,None]=None , str_expr2:Union[str_expr2,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.str_expr1 = str_expr1
    self.str_expr2 = str_expr2
  def main(self):
    raise NotImplementedError("main() must be implemented for str_neq_expr class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for str_neq_expr class")

class str_gt_expr(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , str_expr1:Union[str_expr1,None]=None , str_expr2:Union[str_expr2,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.str_expr1 = str_expr1
    self.str_expr2 = str_expr2
  def main(self):
    raise NotImplementedError("main() must be implemented for str_gt_expr class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for str_gt_expr class")

class str_geq_expr(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , str_expr1:Union[str_expr1,None]=None , str_expr2:Union[str_expr2,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.str_expr1 = str_expr1
    self.str_expr2 = str_expr2
  def main(self):
    raise NotImplementedError("main() must be implemented for str_geq_expr class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for str_geq_expr class")

class str_le_expr(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , str_expr1:Union[str_expr1,None]=None , str_expr2:Union[str_expr2,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.str_expr1 = str_expr1
    self.str_expr2 = str_expr2
  def main(self):
    raise NotImplementedError("main() must be implemented for str_le_expr class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for str_le_expr class")

class str_leq_expr(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , str_expr1:Union[str_expr1,None]=None , str_expr2:Union[str_expr2,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.str_expr1 = str_expr1
    self.str_expr2 = str_expr2
  def main(self):
    raise NotImplementedError("main() must be implemented for str_leq_expr class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for str_leq_expr class")
class str_expr1(PipeNode) : pass
class str_expr2(PipeNode) : pass

class num_eq_expr(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , num_expr1:Union[num_expr1,None]=None , num_expr2:Union[num_expr2,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.num_expr1 = num_expr1
    self.num_expr2 = num_expr2
  def main(self):
    raise NotImplementedError("main() must be implemented for num_eq_expr class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for num_eq_expr class")

class num_neq_expr(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , num_expr1:Union[num_expr1,None]=None , num_expr2:Union[num_expr2,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.num_expr1 = num_expr1
    self.num_expr2 = num_expr2
  def main(self):
    raise NotImplementedError("main() must be implemented for num_neq_expr class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for num_neq_expr class")

class num_gt_expr(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , num_expr1:Union[num_expr1,None]=None , num_expr2:Union[num_expr2,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.num_expr1 = num_expr1
    self.num_expr2 = num_expr2
  def main(self):
    raise NotImplementedError("main() must be implemented for num_gt_expr class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for num_gt_expr class")

class num_geq_expr(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , num_expr1:Union[num_expr1,None]=None , num_expr2:Union[num_expr2,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.num_expr1 = num_expr1
    self.num_expr2 = num_expr2
  def main(self):
    raise NotImplementedError("main() must be implemented for num_geq_expr class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for num_geq_expr class")

class num_le_expr(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , num_expr1:Union[num_expr1,None]=None , num_expr2:Union[num_expr2,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.num_expr1 = num_expr1
    self.num_expr2 = num_expr2
  def main(self):
    raise NotImplementedError("main() must be implemented for num_le_expr class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for num_le_expr class")

class num_leq_expr(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , num_expr1:Union[num_expr1,None]=None , num_expr2:Union[num_expr2,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.num_expr1 = num_expr1
    self.num_expr2 = num_expr2
  def main(self):
    raise NotImplementedError("main() must be implemented for num_leq_expr class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for num_leq_expr class")
class num_expr1(PipeNode) : pass
class num_expr2(PipeNode) : pass

class eq_expr(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , bool_logic_expr1:Union[bool_logic_expr1,None]=None , bool_logic_expr2:Union[bool_logic_expr2,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.bool_logic_expr1 = bool_logic_expr1
    self.bool_logic_expr2 = bool_logic_expr2
  def main(self):
    raise NotImplementedError("main() must be implemented for eq_expr class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for eq_expr class")

class neq_expr(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , bool_logic_expr1:Union[bool_logic_expr1,None]=None , bool_logic_expr2:Union[bool_logic_expr2,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.bool_logic_expr1 = bool_logic_expr1
    self.bool_logic_expr2 = bool_logic_expr2
  def main(self):
    raise NotImplementedError("main() must be implemented for neq_expr class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for neq_expr class")

class gt_expr(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , bool_logic_expr1:Union[bool_logic_expr1,None]=None , bool_logic_expr2:Union[bool_logic_expr2,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.bool_logic_expr1 = bool_logic_expr1
    self.bool_logic_expr2 = bool_logic_expr2
  def main(self):
    raise NotImplementedError("main() must be implemented for gt_expr class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for gt_expr class")

class geq_expr(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , bool_logic_expr1:Union[bool_logic_expr1,None]=None , bool_logic_expr2:Union[bool_logic_expr2,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.bool_logic_expr1 = bool_logic_expr1
    self.bool_logic_expr2 = bool_logic_expr2
  def main(self):
    raise NotImplementedError("main() must be implemented for geq_expr class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for geq_expr class")

class le_expr(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , bool_logic_expr1:Union[bool_logic_expr1,None]=None , bool_logic_expr2:Union[bool_logic_expr2,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.bool_logic_expr1 = bool_logic_expr1
    self.bool_logic_expr2 = bool_logic_expr2
  def main(self):
    raise NotImplementedError("main() must be implemented for le_expr class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for le_expr class")

class leq_expr(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , bool_logic_expr1:Union[bool_logic_expr1,None]=None , bool_logic_expr2:Union[bool_logic_expr2,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.bool_logic_expr1 = bool_logic_expr1
    self.bool_logic_expr2 = bool_logic_expr2
  def main(self):
    raise NotImplementedError("main() must be implemented for leq_expr class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for leq_expr class")

class not_expr(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , bool_logic_expr1:Union[bool_logic_expr1,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.bool_logic_expr1 = bool_logic_expr1
  def main(self):
    raise NotImplementedError("main() must be implemented for not_expr class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for not_expr class")
class bool_logic_expr1(PipeNode) : pass
class bool_logic_expr2(PipeNode) : pass

class fuzzy_eq_expr(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , fuzzy_logic_expr1:Union[fuzzy_logic_expr1,None]=None , fuzzy_logic_expr2:Union[fuzzy_logic_expr2,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.fuzzy_logic_expr1 = fuzzy_logic_expr1
    self.fuzzy_logic_expr2 = fuzzy_logic_expr2
  def main(self):
    raise NotImplementedError("main() must be implemented for fuzzy_eq_expr class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for fuzzy_eq_expr class")

class fuzzy_not_expr(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , fuzzy_logic_expr1:Union[fuzzy_logic_expr1,None]=None , fuzzy_logic_expr2:Union[fuzzy_logic_expr2,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.fuzzy_logic_expr1 = fuzzy_logic_expr1
    self.fuzzy_logic_expr2 = fuzzy_logic_expr2
  def main(self):
    raise NotImplementedError("main() must be implemented for fuzzy_not_expr class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for fuzzy_not_expr class")
class compound_fuzzy_logic(PipeNode) : pass

class binary_fuzzy_logic(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , fuzzy_logic_expr1:Union[fuzzy_logic_expr1,None]=None , fuzzy_operator:Union[fuzzy_operator,None]=None , fuzzy_logic_expr2:Union[fuzzy_logic_expr2,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.fuzzy_logic_expr1 = fuzzy_logic_expr1
    self.fuzzy_operator = fuzzy_operator
    self.fuzzy_logic_expr2 = fuzzy_logic_expr2
  def main(self):
      lhs = self.fuzzy_logic_expr1.output
      rhs = self.fuzzy_logic_expr2.output
      
      # Operator handling
      op_token = self.fuzzy_operator.output if hasattr(self.fuzzy_operator, 'output') else self.fuzzy_operator

      op_str = str(op_token).upper()
      func_name = ".__and__"
      if "OR" in op_str: func_name = ".__or__"
      elif "XOR" in op_str: func_name = ".__xor__"
      
      target = f"mask_{self.compile_ctx.get_unique_id()}" if hasattr(self.compile_ctx, 'get_unique_id') else "mask_fuzzy"
      self.ppssa_ctx = self.ppssa_ctx.add_op(target_var=target, func_name=func_name, args=[lhs, rhs])
      self.output = target
      return True

  def generate(self):
    pass

class negation_fuzzy_logic(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , fuzzy_logic_expr1:Union[fuzzy_logic_expr1,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.fuzzy_logic_expr1 = fuzzy_logic_expr1
  def main(self):
    raise NotImplementedError("main() must be implemented for negation_fuzzy_logic class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for negation_fuzzy_logic class")
class fuzzy_operator(PipeNode) : pass
class fuzzy_logic_expr1(PipeNode) : pass
class fuzzy_logic_expr2(PipeNode) : pass
class udf_function(PipeNode) : pass
class udtf_function(PipeNode) : pass

class udf_expr(BaseNode) :
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , udf_function:Union[udf_function,None]=None, function_args:Union['function_args',None]=None ):
    super().__init__(compile_ctx, parent)
    self.udf_function = udf_function
    self.function_args = function_args
  def main(self):
      if self.function_args:
          args = self.function_args.output
      else:
          args = ""
      self.output = f"{self.udf_function.output}({args})"
      return True
  def generate(self):
      if self.function_args:
          args = self.function_args.output
      else:
          args = ""
      self.output = f"{self.udf_function.output}({args})"

class udtf_expr(BaseNode) :
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , udtf_function:Union[udtf_function,None]=None, function_args:Union['function_args',None]=None ):
    super().__init__(compile_ctx, parent)
    self.udtf_function = udtf_function
    self.function_args = function_args
  def main(self):
      if self.function_args:
          args = self.function_args.output
      else:
          args = ""
      self.output = f"{self.udtf_function.output}({args})"
      return True
  def generate(self):
      if self.function_args:
          args = self.function_args.output
      else:
          args = ""
      self.output = f"{self.udtf_function.output}({args})"

class function_name(PipeNode) : pass

class scoped_function_name(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , function_name_part:Union[list[function_name_part],None]=None): 
    super().__init__(compile_ctx, parent)
    self.function_name_part = function_name_part
  def main(self):
      parts = []
      if self.function_name_part:
          items = self.function_name_part if isinstance(self.function_name_part, list) else [self.function_name_part]
          for part in items:
              parts.append(part.output)
      self.output = ".".join(parts)
      return True

  def generate(self):
      parts = []
      if self.function_name_part:
          items = self.function_name_part if isinstance(self.function_name_part, list) else [self.function_name_part]
          for part in items:
              parts.append(part.output)
      self.output = ".".join(parts)
class function_name_part(PipeNode) : pass
class function_args(PipeNode) : 
  def main(self):
      if self.val:
          self.val.ppssa_ctx = self.ppssa_ctx
          if not self.val.autocomplete(): return False
          self.output = self.val.output
          self.ssa_args = getattr(self.val, 'ssa_args', [])
          self.ssa_kwargs = getattr(self.val, 'ssa_kwargs', {})
          self.ppssa_ctx = self.val.ppssa_ctx
      return True
  def generate(self):
      if self.val:
          self.val.generate()
          self.output = self.val.output

class function_arg_positional_named(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , function_arg_positional:Union[function_arg_positional,None]=None , function_arg_seq_named:Union[function_arg_seq_named,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.function_arg_positional = function_arg_positional
    self.function_arg_seq_named = function_arg_seq_named
  def main(self):
      self.function_arg_positional.ppssa_ctx = self.ppssa_ctx
      if not self.function_arg_positional.autocomplete(): return False
      
      self.function_arg_seq_named.ppssa_ctx = self.ppssa_ctx
      if not self.function_arg_seq_named.autocomplete(): return False
      
      self.output = f"{self.function_arg_positional.output}, {self.function_arg_seq_named.output}"
      self.ssa_args = getattr(self.function_arg_positional, 'ssa_args', [])
      self.ssa_kwargs = getattr(self.function_arg_seq_named, 'ssa_kwargs', {})
      return True

  def generate(self):
      self.function_arg_positional.generate()
      self.function_arg_seq_named.generate()
      self.output = f"{self.function_arg_positional.output}, {self.function_arg_seq_named.output}"

class function_arg_seq_named(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , function_arg_named:Union[list[function_arg_named],None]=None): 
    super().__init__(compile_ctx, parent)
    self.function_arg_named = function_arg_named
  def main(self):
      args = []
      if self.function_arg_named:
          items = self.function_arg_named if isinstance(self.function_arg_named, list) else [self.function_arg_named]
          for item in items:
              item.ppssa_ctx = self.ppssa_ctx
              if not item.autocomplete(): return False
              args.append(item.output)
      self.output = ", ".join(args)
      
      kwargs = {}
      if self.function_arg_named:
          items = self.function_arg_named if isinstance(self.function_arg_named, list) else [self.function_arg_named]
          for item in items:
               if hasattr(item, 'ssa_key'):
                   kwargs[item.ssa_key] = item.ssa_value
      self.ssa_kwargs = kwargs
      return True

  def generate(self):
      args = []
      if self.function_arg_named:
          items = self.function_arg_named if isinstance(self.function_arg_named, list) else [self.function_arg_named]
          for item in items:
              item.generate()
              args.append(item.output)
      self.output = ", ".join(args)

class function_arg_positional(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , function_arg_value:Union[list[function_arg_value],None]=None): 
    super().__init__(compile_ctx, parent)
    self.function_arg_value = function_arg_value
  def main(self):
      args = []
      if self.function_arg_value:
          items = self.function_arg_value if isinstance(self.function_arg_value, list) else [self.function_arg_value]
          for item in items:
              item.ppssa_ctx = self.ppssa_ctx
              if not item.autocomplete(): return False
              args.append(item.output)
      self.output = ", ".join(str(a) for a in args)
      self.ssa_args = args
      return True

  def generate(self):
      args = []
      if self.function_arg_value:
          items = self.function_arg_value if isinstance(self.function_arg_value, list) else [self.function_arg_value]
          for item in items:
              item.generate()
              if item.output is not None:
                  args.append(str(item.output))
      self.output = ", ".join(args)

class function_arg_named(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , var_name:Union[var_name,None]=None , function_arg_value:Union[function_arg_value,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.var_name = var_name
    self.function_arg_value = function_arg_value
  def main(self):
      self.var_name.ppssa_ctx = self.ppssa_ctx
      if not self.var_name.autocomplete(): return False
      
      self.function_arg_value.ppssa_ctx = self.ppssa_ctx
      if not self.function_arg_value.autocomplete(): return False
      
      self.output = f"{self.var_name.output}={self.function_arg_value.output}"
      self.ssa_key = self.var_name.output
      self.ssa_value = self.function_arg_value.output
      return True

  def generate(self):
      self.var_name.generate()
      self.function_arg_value.generate()
      self.output = f"{self.var_name.output}={self.function_arg_value.output}"
class function_arg_value(PipeNode) : pass
class select_expr(PipeNode) : pass

class select_no_source(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , columns:Union[columns,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.columns = columns
  def main(self):
    raise NotImplementedError("main() must be implemented for select_no_source class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for select_no_source class")

class select_with_source(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , select_clause:Union[select_clause,None]=None , where_clause:Union[where_clause,None]=None , group_by_clause:Union[group_by_clause,None]=None , having_clause:Union[having_clause,None]=None , qualify_clause:Union[qualify_clause,None]=None , order_by_clause:Union[order_by_clause,None]=None , limit_clause:Union[limit_clause,None]=None , batch_clause:Union[batch_clause,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.select_clause = select_clause
    self.where_clause = where_clause
    self.group_by_clause = group_by_clause
    self.having_clause = having_clause
    self.qualify_clause = qualify_clause
    self.order_by_clause = order_by_clause
    self.limit_clause = limit_clause
    self.batch_clause = batch_clause
  def main(self):
    raise NotImplementedError("main() must be implemented for select_with_source class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for select_with_source class")

class select_expr_brac(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , select_expr:Union[select_expr,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.select_expr = select_expr
  def main(self):
    raise NotImplementedError("main() must be implemented for select_expr_brac class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for select_expr_brac class")
class where_clause(PipeNode) : pass
class group_by_clause(PipeNode) : pass
class order_by_clause(PipeNode) : pass

class where_expr(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , logic_expr:Union[logic_expr,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.logic_expr = logic_expr
  def main(self):
    raise NotImplementedError("main() must be implemented for where_expr class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for where_expr class")

class select_clause(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , top_bottom_clause:Union[top_bottom_clause,None]=None , columns:Union[columns,None]=None , table_sources:Union[table_sources,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.top_bottom_clause = top_bottom_clause
    self.columns = columns
    self.table_sources = table_sources
  def main(self):
    raise NotImplementedError("main() must be implemented for select_clause class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for select_clause class")
class batch_clause(PipeNode) : pass

class batch_expr(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , int_literal:Union[int_literal,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.int_literal = int_literal
  def main(self):
    raise NotImplementedError("main() must be implemented for batch_expr class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for batch_expr class")
class top_bottom_clause(PipeNode) : pass

class top_expr(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , INT_VALUE:Union[INT_VALUE,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.INT_VALUE = INT_VALUE
  def main(self):
    raise NotImplementedError("main() must be implemented for top_expr class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for top_expr class")

class bottom_expr(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , INT_VALUE:Union[INT_VALUE,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.INT_VALUE = INT_VALUE
  def main(self):
    raise NotImplementedError("main() must be implemented for bottom_expr class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for bottom_expr class")
class having_clause(PipeNode) : pass
class qualify_clause(PipeNode) : pass

class having_expr(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , logic_expr:Union[logic_expr,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.logic_expr = logic_expr
  def main(self):
    raise NotImplementedError("main() must be implemented for having_expr class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for having_expr class")

class qualify_expr(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , logic_expr:Union[logic_expr,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.logic_expr = logic_expr
  def main(self):
    raise NotImplementedError("main() must be implemented for qualify_expr class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for qualify_expr class")
class limit_clause(PipeNode) : pass

class limit_expr(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , INT_VALUE:Union[INT_VALUE,None]=None , offset_clause:Union[offset_clause,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.INT_VALUE = INT_VALUE
    self.offset_clause = offset_clause
  def main(self):
    raise NotImplementedError("main() must be implemented for limit_expr class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for limit_expr class")
class offset_clause(PipeNode) : pass

class offset_expr(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , INT_VALUE:Union[INT_VALUE,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.INT_VALUE = INT_VALUE
  def main(self):
    raise NotImplementedError("main() must be implemented for offset_expr class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for offset_expr class")

class table_sources(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , main_table:Union[main_table,None]=None , join_clauses:Union[join_clauses,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.main_table = main_table
    self.join_clauses = join_clauses
  def main(self):
    raise NotImplementedError("main() must be implemented for table_sources class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for table_sources class")
class join_clauses(PipeNode) : pass

class join_expr(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , join_type_expr:Union[list[join_type_expr],None]=None): 
    super().__init__(compile_ctx, parent)
    self.join_type_expr = join_type_expr
  def main(self):
    raise NotImplementedError("main() must be implemented for join_expr class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for join_expr class")
class join_type_expr(PipeNode) : pass

class left_join_clause(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , table_source:Union[table_source,None]=None , join_condition:Union[join_condition,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.table_source = table_source
    self.join_condition = join_condition
  def main(self):
    raise NotImplementedError("main() must be implemented for left_join_clause class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for left_join_clause class")

class right_join_clause(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , table_source:Union[table_source,None]=None , join_condition:Union[join_condition,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.table_source = table_source
    self.join_condition = join_condition
  def main(self):
    raise NotImplementedError("main() must be implemented for right_join_clause class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for right_join_clause class")

class inner_join_clause(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , table_source:Union[table_source,None]=None , join_condition:Union[join_condition,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.table_source = table_source
    self.join_condition = join_condition
  def main(self):
    raise NotImplementedError("main() must be implemented for inner_join_clause class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for inner_join_clause class")

class outer_join_clause(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , table_source:Union[table_source,None]=None , join_condition:Union[join_condition,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.table_source = table_source
    self.join_condition = join_condition
  def main(self):
    raise NotImplementedError("main() must be implemented for outer_join_clause class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for outer_join_clause class")

class full_join_clause(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , table_source:Union[table_source,None]=None , join_condition:Union[join_condition,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.table_source = table_source
    self.join_condition = join_condition
  def main(self):
    raise NotImplementedError("main() must be implemented for full_join_clause class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for full_join_clause class")

class cross_join_clause(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , table_source:Union[table_source,None]=None , join_condition:Union[join_condition,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.table_source = table_source
    self.join_condition = join_condition
  def main(self):
    raise NotImplementedError("main() must be implemented for cross_join_clause class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for cross_join_clause class")

class natural_left_join_clause(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , table_source:Union[table_source,None]=None , join_condition:Union[join_condition,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.table_source = table_source
    self.join_condition = join_condition
  def main(self):
    raise NotImplementedError("main() must be implemented for natural_left_join_clause class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for natural_left_join_clause class")

class natural_right_join_clause(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , table_source:Union[table_source,None]=None , join_condition:Union[join_condition,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.table_source = table_source
    self.join_condition = join_condition
  def main(self):
    raise NotImplementedError("main() must be implemented for natural_right_join_clause class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for natural_right_join_clause class")

class natural_full_join_clause(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , table_source:Union[table_source,None]=None , join_condition:Union[join_condition,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.table_source = table_source
    self.join_condition = join_condition
  def main(self):
    raise NotImplementedError("main() must be implemented for natural_full_join_clause class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for natural_full_join_clause class")

class natural_cross_join_clause(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , table_source:Union[table_source,None]=None , join_condition:Union[join_condition,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.table_source = table_source
    self.join_condition = join_condition
  def main(self):
    raise NotImplementedError("main() must be implemented for natural_cross_join_clause class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for natural_cross_join_clause class")

class natural_inner_join_clause(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , table_source:Union[table_source,None]=None , join_condition:Union[join_condition,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.table_source = table_source
    self.join_condition = join_condition
  def main(self):
    raise NotImplementedError("main() must be implemented for natural_inner_join_clause class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for natural_inner_join_clause class")

class natural_outer_join_clause(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , table_source:Union[table_source,None]=None , join_condition:Union[join_condition,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.table_source = table_source
    self.join_condition = join_condition
  def main(self):
    raise NotImplementedError("main() must be implemented for natural_outer_join_clause class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for natural_outer_join_clause class")

class dot_join_clause(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , table_source:Union[table_source,None]=None , dot_join_align:Union[dot_join_align,None]=None , dot_join_into:Union[dot_join_into,None]=None , dot_join_using:Union[dot_join_using,None]=None , dot_join_results:Union[dot_join_results,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.table_source = table_source
    self.dot_join_align = dot_join_align
    self.dot_join_into = dot_join_into
    self.dot_join_using = dot_join_using
    self.dot_join_results = dot_join_results
  def main(self):
    raise NotImplementedError("main() must be implemented for dot_join_clause class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for dot_join_clause class")

class dot_join_using(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , dot_join_core_exprs:Union[dot_join_core_exprs,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.dot_join_core_exprs = dot_join_core_exprs
  def main(self):
    raise NotImplementedError("main() must be implemented for dot_join_using class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for dot_join_using class")
class dot_join_core_exprs(PipeNode) : pass

class dot_join_condition_einsum(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None): 
    super().__init__(compile_ctx, parent)
    pass
  def main(self):
    raise NotImplementedError("main() must be implemented for dot_join_condition_einsum class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for dot_join_condition_einsum class")

class dot_join_condition_cdist_minkowski(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , int_expr:Union[int_expr,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.int_expr = int_expr
  def main(self):
    raise NotImplementedError("main() must be implemented for dot_join_condition_cdist_minkowski class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for dot_join_condition_cdist_minkowski class")

class dot_join_align(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , column_exprs:Union[column_exprs,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.column_exprs = column_exprs
  def main(self):
    raise NotImplementedError("main() must be implemented for dot_join_align class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for dot_join_align class")

class dot_join_into(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , column_exprs:Union[column_exprs,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.column_exprs = column_exprs
  def main(self):
    raise NotImplementedError("main() must be implemented for dot_join_into class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for dot_join_into class")

class dot_join_results(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , column_name:Union[column_name,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.column_name = column_name
  def main(self):
    raise NotImplementedError("main() must be implemented for dot_join_results class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for dot_join_results class")

class join_condition(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , logic_expr:Union[logic_expr,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.logic_expr = logic_expr
  def main(self):
    raise NotImplementedError("main() must be implemented for join_condition class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for join_condition class")
class main_table(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None, table_source:Union['table_source',None]=None ): 
    super().__init__(compile_ctx, parent)
    self.val = table_source
  def autocomplete(self, visited_stack={}):
      if visited_stack.get(id(self)) == True: return True
      try:
          completed_flag = self.main()
          visited_stack[id(self)] = True
          return completed_flag
      except Exception as e:
          class_name = self.__class__.__name__
          raise Exception(f"Error in {class_name}.autocomplete: {e}")

  def main(self): 
      if self.val:
          self.val.ppssa_ctx = self.ppssa_ctx # Propagate Context
          if hasattr(self.val, 'autocomplete'):
              if not self.val.autocomplete(): return False
          self.output = self.val.output
          self.ppssa_ctx = self.val.ppssa_ctx
   
      return True
  def generate(self): 
      if self.val: self.output = self.val.output



class table_source(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , table_expr:Union[table_expr,None]=None , table_alias:Union[table_alias,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.table_expr = table_expr
    self.table_alias = table_alias
  def autocomplete(self, visited_stack={}):
      if visited_stack.get(id(self)) == True: return True
      try:
          completed_flag = self.main()
          visited_stack[id(self)] = True
          return completed_flag
      except Exception as e:
          class_name = self.__class__.__name__
          raise Exception(f"Error in {class_name}.autocomplete: {e}")

  def main(self):
      if self.table_expr:
          self.table_expr.ppssa_ctx = self.ppssa_ctx
          if not self.table_expr.autocomplete(): return False
          self.output = self.table_expr.output
          self.ppssa_ctx = self.table_expr.ppssa_ctx
    
      return True

  def generate(self):
      pass

class table_expr(PipeNode) : pass

class optimized_table_expr(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , table_identifier:Union[table_identifier,None]=None , function_args:Union[function_args,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.table_identifier = table_identifier
    self.function_args = function_args
  def main(self):
      # 1. Resolve table/function Name
      self.table_identifier.ppssa_ctx = self.ppssa_ctx
      if not self.table_identifier.autocomplete(): return False
      func_var = self.table_identifier.output
      
      # 2. Process Arguments
      args = []
      kwargs = {}
      
      if self.function_args:
          self.function_args.ppssa_ctx = self.ppssa_ctx
          if not self.function_args.autocomplete(): return False
          args = getattr(self.function_args, 'ssa_args', [])
          kwargs = getattr(self.function_args, 'ssa_kwargs', {})
          self.ppssa_ctx = self.function_args.ppssa_ctx

      # 3. Generate SSA Op
      # func_var is the variable holding the function (from get_table)
      # We want target = func_var(args...)
      
      unique_id = getattr(self.compile_ctx, 'get_unique_id', lambda: 'unknown')()
      target = f"df_{unique_id}"
      
      self.ppssa_ctx = self.ppssa_ctx.add_op(
          target_var=target,
          func_name=func_var,
          args=args,
          kwargs=kwargs
      )
      self.output = target
      return True
  def generate(self):
      self.table_identifier.generate()
      
      args = ""
      if self.function_args:
          self.function_args.generate()
          args = self.function_args.output
      
      self.output = f"{self.table_identifier.output}({args})"

class table_identifier(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , table_name:Union[list[table_name],None]=None): 
    super().__init__(compile_ctx, parent)
    self.table_name = table_name if isinstance(table_name, list) else [table_name] if table_name else []
  def main(self):
    parts = []
    if self.table_name:
        for tn in self.table_name:
            # Assuming PipeNode val is the string token
            if hasattr(tn, 'val') and tn.val:
                parts.append(str(tn.val))
            elif hasattr(tn, 'output'):
                parts.append(str(tn.output))
    self.output = ".".join(parts)
    # Generate SSA load
    name = self.output
    if self.ppssa_ctx:
        target = f"df_{self.compile_ctx.get_unique_id()}" if hasattr(self.compile_ctx, 'get_unique_id') else f"df_{name}"
        self.ppssa_ctx = self.ppssa_ctx.add_op(
            target_var=target,
            func_name="get_table",
            args=[f'"{name}"']
        )
        self.output = target

    return True
  def generate(self):
    pass

class table_alias(PipeNode) : pass
class table_name(PipeNode) : pass

class columns(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , column:Union[column,None]=None , next_columns:Union[next_columns,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.column = column
    self.next_columns = next_columns
  def main(self):
      self.output = []
      self.raw_output = []
      
      # Save table context
      table_var = getattr(self.ppssa_ctx, 'current_var_name', None)
      
      if self.column:
          self.column.ppssa_ctx = self.ppssa_ctx
          if not self.column.autocomplete(): return False
          self.output.append(self.column.output)
          self.raw_output.append(getattr(self.column, 'raw_column_name', None))
          self.ppssa_ctx = self.column.ppssa_ctx # Thread context
      
      # Restore for next column
      if table_var and self.ppssa_ctx:
           self.ppssa_ctx.current_var_name = table_var
           
      if self.next_columns:
          self.next_columns.ppssa_ctx = self.ppssa_ctx
          if not self.next_columns.autocomplete(): return False
          if isinstance(self.next_columns.output, list):
              self.output.extend(self.next_columns.output)
              self.raw_output.extend(getattr(self.next_columns, 'raw_output', []))
          elif self.next_columns.output:
               self.output.append(self.next_columns.output)
               self.raw_output.append(getattr(self.next_columns, 'raw_column_name', None))
          self.ppssa_ctx = self.next_columns.ppssa_ctx # Thread context
      return True
  def generate(self):
    pass

class next_columns(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None, chain_next_column:Union['chain_next_column',None]=None ): 
    super().__init__(compile_ctx, parent)
    self.val = chain_next_column
  def main(self): 
      if self.val:
          self.val.ppssa_ctx = self.ppssa_ctx
          if not self.val.autocomplete(): return False
          self.output = self.val.output
          if hasattr(self.val, 'raw_output'):
               self.raw_output = self.val.raw_output
          self.ppssa_ctx = self.val.ppssa_ctx # Thread context
      else:
          self.output = []
          self.raw_output = []
      return True
  def generate(self): 
      pass


class chain_next_column(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , column:Union[column,None]=None , next_columns:Union[next_columns,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.column = column
    self.next_columns = next_columns
  def main(self):
      self.output = []
      self.raw_output = []
      
      # Save table context
      table_var = getattr(self.ppssa_ctx, 'current_var_name', None)
      
      if self.column:
          self.column.ppssa_ctx = self.ppssa_ctx
          if not self.column.autocomplete(): return False
          self.output.append(self.column.output)
          self.raw_output.append(getattr(self.column, 'raw_column_name', None))
          self.ppssa_ctx = self.column.ppssa_ctx # Thread context
      
      # Restore for next column
      if table_var and self.ppssa_ctx:
           self.ppssa_ctx.current_var_name = table_var
           
      if self.next_columns:
          self.next_columns.ppssa_ctx = self.ppssa_ctx
          if not self.next_columns.autocomplete(): return False
          if isinstance(self.next_columns.output, list):
              self.output.extend(self.next_columns.output)
              self.raw_output.extend(getattr(self.next_columns, 'raw_output', []))
          elif self.next_columns.output:
               self.output.append(self.next_columns.output)
               self.raw_output.append(getattr(self.next_columns, 'raw_column_name', None))
          self.ppssa_ctx = self.next_columns.ppssa_ctx # Thread context
      return True
  def generate(self):
    pass

class column(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None, unoptimized_column:Union['unoptimized_column',None]=None , optimized_column:Union['optimized_column',None]=None, optimized_inplace_column:Union['optimized_inplace_column',None]=None ): 
    super().__init__(compile_ctx, parent)
    # Set val to whichever is not None
    self.val = unoptimized_column or optimized_column or optimized_inplace_column
  def main(self): 
      if self.val:
          self.val.ppssa_ctx = self.ppssa_ctx 
          if not self.val.autocomplete(): return False
          self.output = self.val.output
          if hasattr(self.val, 'raw_column_name'):
               self.raw_column_name = self.val.raw_column_name
               # print(f"DEBUG COLUMN: Set raw {self.raw_column_name}")
          # else:
               # print(f"DEBUG COLUMN: Val {type(self.val)} has no raw_column_name")
          self.ppssa_ctx = self.val.ppssa_ctx # Thread context
      return True
  def generate(self): 
      pass



class column_expr(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None, expr:Union['expr',None]=None, column_identifier:Union['column_identifier',None]=None, vec_expr_brac:Union['vec_expr_brac',None]=None, value:Union['value',None]=None): 
    super().__init__(compile_ctx, parent)
    self.expr = expr
    self.column_identifier = column_identifier
    self.vec_expr_brac = vec_expr_brac
    self.value = value
    # internal memory data
    self.raw_column_name = None
  def main(self):
      # print(f"DEBUG COLUMN_EXPR: expr={self.expr}, col={self.column_identifier}")
      if self.expr:
          self.expr.ppssa_ctx = self.ppssa_ctx
          if not self.expr.autocomplete(): return False
          self.output = self.expr.output
          if hasattr(self.expr, 'raw_column_name'):
             self.raw_column_name = self.expr.raw_column_name
          self.ppssa_ctx = self.expr.ppssa_ctx
      elif self.column_identifier:
          self.column_identifier.ppssa_ctx = self.ppssa_ctx
          if not self.column_identifier.autocomplete(): return False
          self.output = self.column_identifier.output
          if hasattr(self.column_identifier, 'raw_column_name'):
              self.raw_column_name = self.column_identifier.raw_column_name
          self.ppssa_ctx = self.column_identifier.ppssa_ctx
      elif self.vec_expr_brac:
          self.vec_expr_brac.ppssa_ctx = self.ppssa_ctx
          if not self.vec_expr_brac.autocomplete(): return False
          self.output = self.vec_expr_brac.output
          if hasattr(self.vec_expr_brac, 'raw_column_name'):
              self.raw_column_name = self.vec_expr_brac.raw_column_name
          self.ppssa_ctx = self.vec_expr_brac.ppssa_ctx
      elif self.value:
          self.value.ppssa_ctx = self.ppssa_ctx
          if not self.value.autocomplete(): return False
          self.output = self.value.output
          self.ppssa_ctx = self.value.ppssa_ctx

      return True

  def generate(self):
      if self.expr:
          self.expr.generate()
          self.output = self.expr.output
      elif self.column_identifier:
          self.column_identifier.generate()
          self.output = self.column_identifier.output
      elif self.vec_expr_brac:
          self.vec_expr_brac.generate()
          self.output = self.vec_expr_brac.output

class unoptimized_column(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , column_expr:Union[column_expr,None]=None , alias_clause:Union[alias_clause,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.column_expr = column_expr
    self.alias_clause = alias_clause
  def main(self):
      if self.column_expr:
          self.column_expr.ppssa_ctx = self.ppssa_ctx
          if not self.column_expr.autocomplete(): return False
          self.output = self.column_expr.output
          #if hasattr(self.column_expr, 'raw_column_name'):
          #     self.raw_column_name = self.column_expr.raw_column_name
               # print(f"DEBUG UNOPT: Set raw {self.raw_column_name}")
          # else:
               # print(f"DEBUG UNOPT: Expr has no raw_column_name")
          self.ppssa_ctx = self.column_expr.ppssa_ctx # Thread context
      
      if self.alias_clause and not isinstance(self.alias_clause, blank):
          # TODO handle alias
          pass
      return True
  def generate(self):
    pass


class optimized_column(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , column_expr:Union[column_expr,None]=None , alias_clause:Union[alias_clause,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.column_expr = column_expr
    self.alias_clause = alias_clause
  def main(self):
      # 1. Evaluate Column Expr
      if self.column_expr:
          self.column_expr.ppssa_ctx = self.ppssa_ctx
          if not self.column_expr.autocomplete(): return False
          self.output = self.column_expr.output
          
      # 2. Evaluate Alias (if any)
      if self.alias_clause and not isinstance(self.alias_clause, blank):
           self.alias_clause.ppssa_ctx = self.ppssa_ctx
           if not self.alias_clause.autocomplete(): return False
           
           alias_name = self.alias_clause.output
           if alias_name:
               # Map old name/var to new alias
               # In SSA, we usually track (var_name, col_name)
               # But here self.output is likely the var_name (e.g. "col_sl" or "vec_1")
               # We need to tell the SELECT clause to use this alias.
               # simpler way: return the alias as the output name?
               # No, output should be the variable name.
               # BUT select_clause.columns needs to know the target column name.
               # We can attach metadata to self.
               self.alias = alias_name
               
      return True

  def generate(self):
    pass

class optimized_inplace_column(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , column_expr:Union[column_expr,None]=None , alias_clause:Union[alias_clause,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.column_expr = column_expr
    self.alias_clause = alias_clause
  def main(self):
    raise NotImplementedError("main() must be implemented for optimized_inplace_column class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for optimized_inplace_column class")
class column_expr(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None, 
               expr:Union['expr',None]=None, 
               select_all:Union['select_all',None]=None,
               column_identifier:Union['column_identifier',None]=None,
               agg_expr:Union['agg_expr',None]=None,
               window_expr:Union['window_expr',None]=None,
               udf_expr:Union['udf_expr',None]=None,
               udaf_expr:Union['udaf_expr',None]=None,
               value:Union['value',None]=None,
               column_expr_brac:Union['column_expr_brac',None]=None): 
    super().__init__(compile_ctx, parent)
    self.val = expr or select_all or column_identifier or agg_expr or window_expr or udf_expr or udaf_expr or value or column_expr_brac
  def main(self): 
      if self.val:
          self.val.ppssa_ctx = self.ppssa_ctx
          if not self.val.autocomplete(): return False
          self.output = self.val.output
          if hasattr(self.val, 'raw_column_name'):
               self.raw_column_name = self.val.raw_column_name
          self.ppssa_ctx = self.val.ppssa_ctx # Thread context
      return True
  def generate(self): 
      pass


class column_expr_brac(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , column_expr:Union[column_expr,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.column_expr = column_expr
  def main(self):
    raise NotImplementedError("main() must be implemented for column_expr_brac class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for column_expr_brac class")
class select_all(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None, star_expr:Union['star_expr',None]=None ): 
    super().__init__(compile_ctx, parent)
    self.val = star_expr
  def main(self): 
      if self.val:
          self.val.ppssa_ctx = self.ppssa_ctx
          if not self.val.autocomplete(): return False
          self.output = self.val.output
      return True
  def generate(self): 
      pass


class star_expr(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , except_clause:Union[except_clause,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.except_clause = except_clause
  def main(self):
      self.output = "*"
      # TODO handle except
      return True
  def generate(self):
    pass

class except_clause(PipeNode) : pass

class except_expr(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , column_names:Union[column_names,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.column_names = column_names
  def main(self):
    raise NotImplementedError("main() must be implemented for except_expr class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for except_expr class")
class column_identifier(BaseNode):
    def __init__(self, compile_ctx, parent=None, column_name=None, star_clause=None, column_names=None):
        super().__init__(compile_ctx, parent)
        self.val = column_name or star_clause or column_names
        
    def main(self):
        # Delegate to child (column_name, star_clause, etc)
        # But for column_name, we want to load the column specific var
        if self.val:
             self.val.ppssa_ctx = self.ppssa_ctx
             if not self.val.autocomplete(): return False
             
             child_out = self.val.output
             
             # If child output is a string (column name), generate load op
             # But proper context is needed.
             # Only load if we are in an expression context?
             # Actually, simpler: Always load. 
             # Exception: star_clause which might return complex object? 
             # For now handle string.
             
             if isinstance(child_out, str):
                 self.raw_column_name = child_out
                 # We emit a call to resolve_col so python evaluation can dynamically 
                 # catch things like parameters or CTE alias variables at execution time.
                 self.output = f"resolve_col('{child_out}', param_dict)"
             else:
                 self.output = child_out
        return True

    def generate(self): pass

class column_names(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , column_name:Union[list[column_name],None]=None):
    super().__init__(compile_ctx, parent)
    self.column_name = column_name if isinstance(column_name, list) else [column_name] if column_name else []
  def main(self):
      out = []
      for item in self.column_name:
          item.ppssa_ctx = self.ppssa_ctx
          if not item.autocomplete(): return False
          out.append(item.output)
      self.output = ".".join(str(x) for x in out)
      return True
  def generate(self):
      cols = []
      if self.column_name:
          for item in self.column_name:
              item.generate()
              cols.append(item.output)
      self.output = ", ".join(cols)

class column_exprs(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , column_expr:Union[list[column_expr],None]=None): 
    super().__init__(compile_ctx, parent)
    self.column_expr = column_expr if isinstance(column_expr, list) else [column_expr] if column_expr else []
  def main(self):
      self.output = []
      for item in self.column_expr:
          item.ppssa_ctx = self.ppssa_ctx
          if not item.autocomplete(): return False
          self.output.append(item.output)
      return True
  def generate(self):
      cols = []
      for item in self.column_expr:
          item.generate()
          cols.append(item.output)
      self.output = ", ".join(cols)

class star_clause(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , column_identifier:Union[column_identifier,None]=None , star_expr:Union[star_expr,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.column_identifier = column_identifier
    self.star_expr = star_expr
  def main(self):
    if self.column_identifier:
        self.column_identifier.ppssa_ctx = self.ppssa_ctx
        if not self.column_identifier.autocomplete(): return False
        
        # Get the table name from column_identifier (e.g. 't' in 't.*')
        table_name = self.column_identifier.raw_column_name if hasattr(self.column_identifier, 'raw_column_name') else self.column_identifier.output
        
        # We need to construct a python expression that will extract columns belonging to `table_name`
        # In Pandas/Torch dataframe, maybe we just pass '*' to __getitem__ but prefix the table name,
        # or we dynamically fetch columns that start with this table name.
        # But wait, looking at the execute_script failure, it tries to do: df_1['*'] if hasattr(df_1, 'cols') and '*' in df_1.cols else t['*']
        # actually, the failure was inside executor where we just selected `*` and it failed. 
        # If it's a star_clause like `t.*`, we can return a string like `f"{table_name}.*"` or `f"{table_name}_*"`
        # Or better yet, we just return the string format:
        if isinstance(table_name, str) and table_name.startswith("resolve_col('"):
             # Clean up if it was wrapped in resolve_col
             table_name = table_name.split("'")[1]
             
        # Just return the string. The query planner will handle it.
        # Wait, the executor does: DataFrame(data={'*': ...}) which failed. We should just output a string representing the star clause.
        # The string representation of a star clause in SQL is usually "table.*".
        self.output = f"'{table_name}.*'"
        self.raw_column_name = f"{table_name}.*"
        
    return True

  def generate(self): pass
class column_name(PipeNode) : pass

class agg_expr(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , agg_function:Union[agg_function,None]=None , agg_arg:Union[agg_arg,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.agg_function = agg_function
    self.agg_arg = agg_arg
  def main(self):
    raise NotImplementedError("main() must be implemented for agg_expr class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for agg_expr class")
class agg_arg(PipeNode) : pass
class agg_function(PipeNode) : pass
class udaf_function(PipeNode) : pass

class udaf_expr(PipeNode) : pass

class udaf_expr_simple(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , udaf_function:Union[udaf_function,None]=None , window_arg:Union['window_arg',None]=None ): 
    super().__init__(compile_ctx, parent)
    self.udaf_function = udaf_function
    self.window_arg = window_arg
  def main(self):
      self.output = f"{self.udaf_function.output}({self.window_arg.output}) OVER ()"
      return True
  def generate(self):
      self.output = f"{self.udaf_function.output}({self.window_arg.output}) OVER ()"

class udaf_expr_with_order(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , udaf_function:Union[udaf_function,None]=None , window_arg:Union['window_arg',None]=None , window_order_by_clause:Union['window_order_by_clause',None]=None ): 
    super().__init__(compile_ctx, parent)
    self.udaf_function = udaf_function
    self.window_arg = window_arg
    self.window_order_by_clause = window_order_by_clause
  def main(self):
      self.output = f"{self.udaf_function.output}({self.window_arg.output}) OVER ({self.window_order_by_clause.output})"
      return True
  def generate(self):
      self.output = f"{self.udaf_function.output}({self.window_arg.output}) OVER ({self.window_order_by_clause.output})"

class udaf_expr_with_partition(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , udaf_function:Union[udaf_function,None]=None , window_arg:Union['window_arg',None]=None , window_partition_by_clause:Union['window_partition_by_clause',None]=None ): 
    super().__init__(compile_ctx, parent)
    self.udaf_function = udaf_function
    self.window_arg = window_arg
    self.window_partition_by_clause = window_partition_by_clause
  def main(self):
      self.output = f"{self.udaf_function.output}({self.window_arg.output}) OVER ({self.window_partition_by_clause.output})"
      return True
  def generate(self):
      self.output = f"{self.udaf_function.output}({self.window_arg.output}) OVER ({self.window_partition_by_clause.output})"

class udaf_expr_with_partition_order(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , udaf_function:Union[udaf_function,None]=None , window_arg:Union['window_arg',None]=None , window_partition_by_clause:Union['window_partition_by_clause',None]=None , window_order_by_clause:Union['window_order_by_clause',None]=None , window_range_clause:Union['window_range_clause',None]=None ): 
    super().__init__(compile_ctx, parent)
    self.udaf_function = udaf_function
    self.window_arg = window_arg
    self.window_partition_by_clause = window_partition_by_clause
    self.window_order_by_clause = window_order_by_clause
    self.window_range_clause = window_range_clause
  def main(self):
      range_str = f" {self.window_range_clause.output}" if self.window_range_clause else ""
      self.output = f"{self.udaf_function.output}({self.window_arg.output}) OVER ({self.window_partition_by_clause.output} {self.window_order_by_clause.output}{range_str})"
      return True
  def generate(self):
      range_str = f" {self.window_range_clause.output}" if self.window_range_clause else ""
      self.output = f"{self.udaf_function.output}({self.window_arg.output}) OVER ({self.window_partition_by_clause.output} {self.window_order_by_clause.output}{range_str})"
class window_expr(PipeNode) : pass

class window_expr_with_partition_order(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , window_function:Union[window_function,None]=None , window_arg:Union[window_arg,None]=None , window_partition_by_clause:Union[window_partition_by_clause,None]=None , window_order_by_clause:Union[window_order_by_clause,None]=None , window_range_clause:Union[window_range_clause,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.window_function = window_function
    self.window_arg = window_arg
    self.window_partition_by_clause = window_partition_by_clause
    self.window_order_by_clause = window_order_by_clause
    self.window_range_clause = window_range_clause
  def main(self):
    raise NotImplementedError("main() must be implemented for window_expr_with_partition_order class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for window_expr_with_partition_order class")

class window_expr_simple(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , window_function:Union[window_function,None]=None , window_arg:Union[window_arg,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.window_function = window_function
    self.window_arg = window_arg
  def main(self):
    raise NotImplementedError("main() must be implemented for window_expr_simple class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for window_expr_simple class")

class window_expr_with_order(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , window_function:Union[window_function,None]=None , window_arg:Union[window_arg,None]=None , window_order_by_clause:Union[window_order_by_clause,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.window_function = window_function
    self.window_arg = window_arg
    self.window_order_by_clause = window_order_by_clause
  def main(self):
    raise NotImplementedError("main() must be implemented for window_expr_with_order class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for window_expr_with_order class")

class window_expr_with_partition(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , window_function:Union[window_function,None]=None , window_arg:Union[window_arg,None]=None , window_partition_by_clause:Union[window_partition_by_clause,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.window_function = window_function
    self.window_arg = window_arg
    self.window_partition_by_clause = window_partition_by_clause
  def main(self):
    raise NotImplementedError("main() must be implemented for window_expr_with_partition class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for window_expr_with_partition class")
class window_arg(PipeNode) : pass
class window_function(PipeNode) : pass
class window_partition_by_clause(PipeNode) : pass

class window_partition_by_expr(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , column_identifier:Union[column_identifier,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.column_identifier = column_identifier
  def main(self):
    raise NotImplementedError("main() must be implemented for window_partition_by_expr class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for window_partition_by_expr class")
class window_order_by_clause(PipeNode) : pass

class window_order_by_expr(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , window_arg:Union[window_arg,None]=None , order_direction:Union[order_direction,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.window_arg = window_arg
    self.order_direction = order_direction
  def main(self):
    raise NotImplementedError("main() must be implemented for window_order_by_expr class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for window_order_by_expr class")
class window_range_clause(PipeNode) : pass
class window_range_expr(PipeNode) : pass

class window_range_curr_following(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , window_following_expr:Union[window_following_expr,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.window_following_expr = window_following_expr
  def main(self):
    raise NotImplementedError("main() must be implemented for window_range_curr_following class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for window_range_curr_following class")

class window_range_curr_preceeding(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , window_preceeding_expr:Union[window_preceeding_expr,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.window_preceeding_expr = window_preceeding_expr
  def main(self):
    raise NotImplementedError("main() must be implemented for window_range_curr_preceeding class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for window_range_curr_preceeding class")

class window_range_preceeding_following(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , window_preceeding_expr:Union[window_preceeding_expr,None]=None , window_following_expr:Union[window_following_expr,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.window_preceeding_expr = window_preceeding_expr
    self.window_following_expr = window_following_expr
  def main(self):
    raise NotImplementedError("main() must be implemented for window_range_preceeding_following class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for window_range_preceeding_following class")
class window_preceeding_expr(PipeNode) : pass
class window_following_expr(PipeNode) : pass

class window_unbounded_preceeding_expr(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None): 
    super().__init__(compile_ctx, parent)
    pass
  def main(self):
    raise NotImplementedError("main() must be implemented for window_unbounded_preceeding_expr class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for window_unbounded_preceeding_expr class")

class window_unbounded_following_expr(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None): 
    super().__init__(compile_ctx, parent)
    pass
  def main(self):
    raise NotImplementedError("main() must be implemented for window_unbounded_following_expr class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for window_unbounded_following_expr class")

class window_bounded_preceeding_expr(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , int_expr:Union[int_expr,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.int_expr = int_expr
  def main(self):
    raise NotImplementedError("main() must be implemented for window_bounded_preceeding_expr class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for window_bounded_preceeding_expr class")

class window_bounded_following_expr(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , int_expr:Union[int_expr,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.int_expr = int_expr
  def main(self):
    raise NotImplementedError("main() must be implemented for window_bounded_following_expr class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for window_bounded_following_expr class")
class alias_clause(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , alias_expr:Union['alias_expr',None]=None ): 
    super().__init__(compile_ctx, parent)
    self.alias_expr = alias_expr
    
  def main(self):
      if self.alias_expr:
          self.alias_expr.ppssa_ctx = self.ppssa_ctx
          if not self.alias_expr.autocomplete(): return False
          self.output = self.alias_expr.output
      return True
      
  def generate(self): pass

class alias_expr(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , column_name:Union[column_name,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.column_name = column_name
  def main(self):
      if self.column_name:
          self.column_name.ppssa_ctx = self.ppssa_ctx
          if not self.column_name.autocomplete(): return False
          self.output = self.column_name.output
      else:
          self.output = None
      return True
      
  def generate(self):
    pass

class group_by_expr(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , group_columns:Union[group_columns,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.group_columns = group_columns
  def main(self):
    raise NotImplementedError("main() must be implemented for group_by_expr class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for group_by_expr class")

class group_columns(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , column_expr:Union[column_expr,None]=None , next_group_columns:Union[next_group_columns,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.column_expr = column_expr
    self.next_group_columns = next_group_columns
  def main(self):
    raise NotImplementedError("main() must be implemented for group_columns class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for group_columns class")
class next_group_columns(PipeNode) : pass

class chain_next_group_columns(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , column_expr:Union[column_expr,None]=None , next_group_columns:Union[next_group_columns,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.column_expr = column_expr
    self.next_group_columns = next_group_columns
  def main(self):
    raise NotImplementedError("main() must be implemented for chain_next_group_columns class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for chain_next_group_columns class")

class order_by_expr(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , order_sequence:Union[order_sequence,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.order_sequence = order_sequence
  def main(self):
    raise NotImplementedError("main() must be implemented for order_by_expr class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for order_by_expr class")

class order_sequence(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , order_column:Union[list[order_column],None]=None): 
    super().__init__(compile_ctx, parent)
    self.order_column = order_column
  def main(self):
    raise NotImplementedError("main() must be implemented for order_sequence class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for order_sequence class")

class order_column(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , column_expr:Union[column_expr,None]=None , order_direction:Union[order_direction,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.column_expr = column_expr
    self.order_direction = order_direction
  def main(self):
    raise NotImplementedError("main() must be implemented for order_column class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for order_column class")
class order_direction(PipeNode) : pass

class blank(BaseNode) :
  def __init__(self, compile_ctx=None, parent:Union[Any,None]=None): 
    super().__init__(compile_ctx, parent)
  def main(self): return True
  def generate(self): pass # do nothing, blank node

# --- Newly Added Classes for SELECT Statement ---

class select_expr(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , select_with_source:Union['select_with_source',None]=None , select_no_source:Union['select_no_source',None]=None ): 
    super().__init__(compile_ctx, parent)
    self.select_with_source = select_with_source
    self.select_no_source = select_no_source
  
  def main(self):
      # Children are already autocompleted by BaseNode.autocomplete()'s iteration.
      # Just propagate output and context from the child that was processed.
      if self.select_with_source:
          # select_with_source.main() already ran during its autocomplete()
          self.output = self.select_with_source.output
          self.ppssa_ctx = self.select_with_source.ppssa_ctx
      elif self.select_no_source:
          self.output = self.select_no_source.output
          self.ppssa_ctx = self.select_no_source.ppssa_ctx
      return True

  def generate(self):
      if self.select_with_source:
          self.select_with_source.generate()
          self.output = self.select_with_source.output
      elif self.select_no_source:
          self.output = self.select_no_source.output
      else:
          self.output = None

class select_no_source(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , columns:Union['columns',None]=None ): 
    super().__init__(compile_ctx, parent)
    self.columns = columns
  def main(self):
    raise NotImplementedError("main() must be implemented for select_no_source class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for select_no_source class")

class select_with_source(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , select_clause:Union['select_clause',None]=None , where_clause:Union['where_clause',None]=None , group_by_clause:Union['group_by_clause',None]=None , having_clause:Union['having_clause',None]=None , qualify_clause:Union['qualify_clause',None]=None , order_by_clause:Union['order_by_clause',None]=None , limit_clause:Union['limit_clause',None]=None , batch_clause:Union['batch_clause',None]=None ): 
    super().__init__(compile_ctx, parent)
    self.select_clause = select_clause
    self.where_clause = where_clause
    self.group_by_clause = group_by_clause
    self.having_clause = having_clause
    self.qualify_clause = qualify_clause
    self.order_by_clause = order_by_clause
    self.limit_clause = limit_clause
    self.batch_clause = batch_clause

  def autocomplete(self, visited_stack={}):
      """Override: select_with_source orchestrates its own children in main().
      BaseNode.autocomplete() would iterate children generically (wrong order, 
      empty ppssa_ctx), then mark them visited. main() tries to re-orchestrate
      but children are already visited, losing all SSA operations.
      """
      print(f"DEBUG: visiting {self.__class__.__name__} id:{id(self)}")
      if visited_stack.get(id(self)) == True:
          return True
      
      try:
          # Skip generic child iteration — main() handles it in proper order
          completed_flag = self.main()
          visited_stack[id(self)] = True
          return completed_flag
      except Exception as e:
          class_name = self.__class__.__name__
          raise Exception(f"Error in {class_name}.autocomplete: {e}")

  def main(self):
      # SSA Implementation
      # 1. Get Source from select_clause.table_sources
      if not self.select_clause or not self.select_clause.table_sources:
          raise ValueError("select_with_source must have a select_clause with table_sources")
      
      # Use current context or create one if missing
      ctx = self.ppssa_ctx
      if ctx is None:
           # Should not happen if initialized correctly, but as fallback:
           from ursina_torch_ssa import PPSSAContext
           ctx = PPSSAContext()
           self.ppssa_ctx = ctx

      # Execute Table Sources
      self.select_clause.table_sources.ppssa_ctx = ctx
      if not self.select_clause.table_sources.autocomplete(): return False
      
      # Update context
      ctx = self.select_clause.table_sources.ppssa_ctx
      self.ppssa_ctx = ctx
      
      current_df_var = self.select_clause.table_sources.output 
      print(f"DEBUG: select_with_source current_df_var: {current_df_var}") 
      
      # 2. WHERE
      if self.where_clause and not isinstance(self.where_clause, blank):
           self.where_clause.ppssa_ctx = ctx
           if not self.where_clause.autocomplete(): return False
           
           ctx = self.where_clause.ppssa_ctx
           self.ppssa_ctx = ctx
           
           if self.where_clause.output:
               current_df_var = self.where_clause.output
      
      # 3. SELECT (Projection)
      # self.select_clause.columns
      self.select_clause.columns.ppssa_ctx = ctx
      if not self.select_clause.columns.autocomplete(): return False
      ctx = self.select_clause.columns.ppssa_ctx
      self.ppssa_ctx = ctx
      
      # Get projection columns
      # print(f"DEBUG TYPE: {type(self.select_clause.columns)}")
      projection_cols = self.select_clause.columns.output
      # print(f"DEBUG PROJECTION COLS: {projection_cols} TYPE: {type(projection_cols)}")
      
      # Resolve original column names using shared map
      column_map = getattr(ctx, 'hash_table', {}).get('column_map', {})
      if column_map:
           projection_cols = [column_map.get(c, c) for c in projection_cols]
      
      # If projection is NOT just "*", apply selection
      # If it is "*", we might skip .select() or explicitely select all?
      # pp.select(df, ["*"]) works? pandas doesn't support select("*"). 
      # But our backend might support it logic wise.
      # For now, if ["*"], we do nothing (select all implied).
      
      print(f"DEBUG PROJECTION COLS VALUE: {projection_cols} (Type: {type(projection_cols)})")
      apply_select = True
      
      # We must correctly check if projection_cols contains our star representation
      # It can be a list of strings, a list of string literals, or a string of a list.
      if isinstance(projection_cols, list) and len(projection_cols) == 1:
          col = projection_cols[0]
          if col == "*" or (isinstance(col, str) and (col.endswith(".*'") or col.endswith('.*"'))):
              apply_select = False
      elif isinstance(projection_cols, str):
          if projection_cols == "*" or projection_cols.endswith(".*'") or projection_cols.endswith('.*"') or projection_cols.endswith(".*']"):
              apply_select = False
              
      # If projection_cols is a single string starting with "vec_" (or just not a list of cols), it's a variable
      elif isinstance(projection_cols, str) and (projection_cols.startswith("vec_") or projection_cols.startswith("vec_var_")) and not projection_cols == "*":
          # It's a variable name, e.g. vec_var_123.
          apply_select = False
          current_df_var = projection_cols
      elif isinstance(projection_cols, list) and len(projection_cols) == 1 and isinstance(projection_cols[0], str) and (projection_cols[0].startswith("vec_") or projection_cols[0].startswith("vec_var_")):
           # It's a list containing a variable name
           apply_select = False
           current_df_var = projection_cols[0]
           ctx.current_var_name = current_df_var # Update context to point to vector
           # print(f"DEBUG SELECT WITH SOURCE: Switching current_df_var to vector {current_df_var}")
          
      if apply_select:
          new_var = f"df_{self.compile_ctx.get_unique_id()}" if hasattr(self.compile_ctx, 'get_unique_id') else "df_sel"
          ctx = ctx.add_op(
              target_var=new_var,
              func_name=".select", # Method call on previous object
              args=[current_df_var, projection_cols]
          )
          current_df_var = new_var
      
      # 4. LIMIT
      if self.limit_clause and not isinstance(self.limit_clause, blank):
          # TODO: Implement Limit
          pass

      # Update our context to the final state
      self.ppssa_ctx = ctx
      self.output = current_df_var
      self._result_var = current_df_var  # Save for generate()
      print(f"DEBUG: select_with_source.main() DONE ppssa_ctx id={id(ctx)} head={ctx.head_node} current_var={ctx.current_var_name}")
      return True

  def generate(self):
      ctx = self.ppssa_ctx
      print(f"DEBUG: select_with_source.generate() ppssa_ctx type={type(ctx).__name__} id={id(ctx)} head={ctx.head_node if ctx else 'N/A'} current_var={getattr(ctx, 'current_var_name', 'N/A')}")
      if ctx:
          # Generate the Code Block
          code = ctx.generate_code()
          print(f"DEBUG: select_with_source.generate() code='{code}'")
          result_var = getattr(self, '_result_var', None) or self.output
          print(f"DEBUG: select_with_source generate result_var: '{result_var}'")
          if result_var is None: result_var = ""
          
          # If the code is completely empty, we didn't perform any operations.
          # We must manually map the resolved head_node (the original df) to our result alias.
          if not code.strip() and result_var and ctx.head_node:
              code = f"{result_var} = get_table('{ctx.head_node}')\n"
              
          self.output = (code, result_var)
      else:
          print("DEBUG: select_with_source generate NO CONTEXT")
          self.output = ("", "")

class select_clause(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , top_bottom_clause:Union['top_bottom_clause',None]=None , columns:Union['columns',None]=None , table_sources:Union['table_sources',None]=None ): 
    super().__init__(compile_ctx, parent)
    self.top_bottom_clause = top_bottom_clause
    self.columns = columns
    self.table_sources = table_sources
  def main(self):
    return True # Helper, logic handled in select_with_source
  def generate(self):
    pass

class table_sources(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , main_table:Union['main_table',None]=None , join_clauses:Union['join_clauses',None]=None ): 
    super().__init__(compile_ctx, parent)
    self.main_table = main_table
    self.join_clauses = join_clauses
  def autocomplete(self, visited_stack={}):
      if visited_stack.get(id(self)) == True: return True
      try:
          completed_flag = self.main()
          visited_stack[id(self)] = True
          return completed_flag
      except Exception as e:
          class_name = self.__class__.__name__
          raise Exception(f"Error in {class_name}.autocomplete: {e}")

  def main(self):
      if self.main_table:
          self.main_table.ppssa_ctx = self.ppssa_ctx
          if not self.main_table.autocomplete(): return False
          self.output = self.main_table.output
          self.ppssa_ctx = self.main_table.ppssa_ctx
   
      
      if self.join_clauses and not isinstance(self.join_clauses, blank):
           # TODO handle joins
           pass
      return True
  def generate(self):
      pass

class join_clauses(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , join_expr:Union[list['join_expr'],None]=None): 
    super().__init__(compile_ctx, parent)
    self.join_expr = join_expr if isinstance(join_expr, list) else [join_expr] if join_expr else []
  def main(self):
    return True
  def generate(self):
    pass

class join_expr(PipeNode) : pass

class where_clause(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , where_expr:Union['where_expr',None]=None ): 
    super().__init__(compile_ctx, parent)
    self.where_expr = where_expr
  def main(self):
      if self.where_expr:
           # Capture table variable
           table_var = self.ppssa_ctx.current_var_name
           
           # Propagate context
           self.where_expr.ppssa_ctx = self.ppssa_ctx
           if not self.where_expr.autocomplete(): return False
           self.ppssa_ctx = self.where_expr.ppssa_ctx
           
           # Get the boolean mask variable
           mask_var = self.where_expr.output
           
           # Apply filtering: new_df = df[mask]
           target = f"df_{self.compile_ctx.get_unique_id()}" if hasattr(self.compile_ctx, 'get_unique_id') else "df_where"
           
           self.ppssa_ctx = self.ppssa_ctx.add_op(
               target_var=target,
               func_name=".__getitem__",
               args=[table_var, mask_var]
           )
           self.output = target
      return True
  def generate(self):
    pass


class where_expr(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , logic_expr:Union[logic_expr,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.logic_expr = logic_expr
  def main(self):
      if self.logic_expr:
          self.logic_expr.ppssa_ctx = self.ppssa_ctx
          if not self.logic_expr.autocomplete(): return False
          self.output = self.logic_expr.output
          self.ppssa_ctx = self.logic_expr.ppssa_ctx
      return True
  def generate(self):
      pass

class group_by_clause(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , group_by_expr:Union['group_by_expr',None]=None ): 
    super().__init__(compile_ctx, parent)
    self.group_by_expr = group_by_expr
  def main(self):
      if self.group_by_expr:
          self.group_by_expr.ppssa_ctx = self.ppssa_ctx
          if not self.group_by_expr.autocomplete(): return False
          self.output = self.group_by_expr.output
      return True
  def generate(self):
      pass


class having_clause(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , having_expr:Union['having_expr',None]=None ): 
    super().__init__(compile_ctx, parent)
    self.having_expr = having_expr
  def main(self):
      if self.having_expr:
          self.having_expr.ppssa_ctx = self.ppssa_ctx
          if not self.having_expr.autocomplete(): return False
          self.output = self.having_expr.output
      return True
  def generate(self):
      pass


class having_expr(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , logic_expr:Union[logic_expr,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.logic_expr = logic_expr
  def main(self):
    raise NotImplementedError("main() must be implemented for having_expr class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for having_expr class")

class qualify_clause(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , qualify_expr:Union['qualify_expr',None]=None ): 
    super().__init__(compile_ctx, parent)
    self.qualify_expr = qualify_expr
  def main(self):
      if self.qualify_expr:
          self.qualify_expr.ppssa_ctx = self.ppssa_ctx
          if not self.qualify_expr.autocomplete(): return False
          self.output = self.qualify_expr.output
      return True
  def generate(self):
      pass


class qualify_expr(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , logic_expr:Union[logic_expr,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.logic_expr = logic_expr
  def main(self):
    raise NotImplementedError("main() must be implemented for qualify_expr class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for qualify_expr class")

class order_by_clause(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , order_by_expr:Union['order_by_expr',None]=None ): 
    super().__init__(compile_ctx, parent)
    self.order_by_expr = order_by_expr
  def main(self):
      if self.order_by_expr:
          self.order_by_expr.ppssa_ctx = self.ppssa_ctx
          if not self.order_by_expr.autocomplete(): return False
          self.output = self.order_by_expr.output
      return True
  def generate(self):
      pass


class limit_clause(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , limit_expr:Union['limit_expr',None]=None ): 
    super().__init__(compile_ctx, parent)
    self.limit_expr = limit_expr
  def main(self):
      if self.limit_expr:
          self.limit_expr.ppssa_ctx = self.ppssa_ctx
          if not self.limit_expr.autocomplete(): return False
          self.output = self.limit_expr.output
      return True
  def generate(self):
      pass


class limit_expr(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , offset_clause:Union['offset_clause',None]=None ): 
    super().__init__(compile_ctx, parent)
    self.offset_clause = offset_clause
  def main(self):
    raise NotImplementedError("main() must be implemented for limit_expr class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for limit_expr class")

class offset_clause(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , offset_expr:Union['offset_expr',None]=None ): 
    super().__init__(compile_ctx, parent)
    self.offset_expr = offset_expr
  def main(self):
      if self.offset_expr:
          self.offset_expr.ppssa_ctx = self.ppssa_ctx
          if not self.offset_expr.autocomplete(): return False
          self.output = self.offset_expr.output
      return True
  def generate(self):
      pass


class offset_expr(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None): 
    super().__init__(compile_ctx, parent)
    pass
  def main(self):
    raise NotImplementedError("main() must be implemented for offset_expr class")
  def generate(self):
    raise NotImplementedError("generate() must be implemented for offset_expr class")

class batch_clause(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , batch_expr:Union['batch_expr',None]=None ): 
    super().__init__(compile_ctx, parent)
    self.batch_expr = batch_expr
  def main(self):
      if self.batch_expr:
          self.batch_expr.ppssa_ctx = self.ppssa_ctx
          if not self.batch_expr.autocomplete(): return False
          self.output = self.batch_expr.output
      return True
  def generate(self):
      if self.batch_expr:
          self.batch_expr.generate()
          self.output = self.batch_expr.output

class batch_expr(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , int_literal:Union['int_literal',None]=None ): 
    super().__init__(compile_ctx, parent)
    self.int_literal = int_literal
  def main(self):
      if self.int_literal:
          self.int_literal.ppssa_ctx = self.ppssa_ctx
          if not self.int_literal.autocomplete(): return False
      return True
  def generate(self):
      if self.int_literal:
          self.int_literal.generate()
          self.output = self.int_literal.output

class top_bottom_clause(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None
    , top_expr:Union['top_expr',None]=None , bottom_expr:Union['bottom_expr',None]=None ): 
    super().__init__(compile_ctx, parent)
    self.top_expr = top_expr
    self.bottom_expr = bottom_expr
  def main(self):
      if self.top_expr:
          self.top_expr.ppssa_ctx = self.ppssa_ctx
          if not self.top_expr.autocomplete(): return False
          self.output = self.top_expr.output
      if self.bottom_expr:
          self.bottom_expr.ppssa_ctx = self.ppssa_ctx
          if not self.bottom_expr.autocomplete(): return False
          self.output = self.bottom_expr.output
      return True
  def generate(self):
      if self.top_expr:
          self.top_expr.generate()
          self.output = self.top_expr.output
      elif self.bottom_expr:
          self.bottom_expr.generate()
          self.output = self.bottom_expr.output

class top_expr(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None, **kwargs): 
    super().__init__(compile_ctx, parent)
    self.val = kwargs.get('int', kwargs.get('INT_VALUE', None))
  def main(self):
      return True
  def generate(self):
      self.output = self.val

class bottom_expr(BaseNode) : 
  def __init__(self, compile_ctx, parent:Union[Any,None]=None, **kwargs): 
    super().__init__(compile_ctx, parent)
    self.val = kwargs.get('int', kwargs.get('INT_VALUE', None))
  def main(self):
      return True
  def generate(self):
      self.output = self.val

# --- SSA Logic Expressions ---

class bool_cmp_expr(PipeNode): pass
class num_cmp_expr(PipeNode): pass
class str_cmp_expr(PipeNode): pass

class num_eq_expr(BaseNode):
    def __init__(self, compile_ctx, parent=None, num_expr1=None, num_expr2=None):
        super().__init__(compile_ctx, parent)
        self.num_expr1 = num_expr1
        self.num_expr2 = num_expr2
    def main(self): return self._logic_op(".__eq__")
    def _logic_op(self, func_name):
        if self.num_expr1: self.num_expr1.ppssa_ctx = self.ppssa_ctx; self.num_expr1.autocomplete(); self.ppssa_ctx = self.num_expr1.ppssa_ctx
        if self.num_expr2: self.num_expr2.ppssa_ctx = self.ppssa_ctx; self.num_expr2.autocomplete(); self.ppssa_ctx = self.num_expr2.ppssa_ctx
        lhs, rhs = self.num_expr1.output, self.num_expr2.output
        print(f"DEBUG _logic_op {func_name}: lhs={lhs}, rhs={rhs}, num_expr2 type={type(self.num_expr2)}, num_expr1 type={type(self.num_expr1)}")
        target = f"mask_{self.compile_ctx.get_unique_id()}" if hasattr(self.compile_ctx, 'get_unique_id') else "mask_op"
        self.ppssa_ctx = self.ppssa_ctx.add_op(target_var=target, func_name=func_name, args=[lhs, rhs])
        self.output = target
        return True
    def generate(self): pass

class num_neq_expr(num_eq_expr):
    def main(self): return self._logic_op(".__ne__")

class num_gt_expr(num_eq_expr):
    def main(self): return self._logic_op(".__gt__")

class num_geq_expr(num_eq_expr):
    def main(self): return self._logic_op(".__ge__")

class num_le_expr(num_eq_expr):
    def main(self): return self._logic_op(".__lt__") 

class num_leq_expr(num_eq_expr):
    def main(self): return self._logic_op(".__le__") 

class str_eq_expr(BaseNode):
    def __init__(self, compile_ctx, parent=None, str_expr1=None, str_expr2=None):
        super().__init__(compile_ctx, parent)
        self.str_expr1 = str_expr1
        self.str_expr2 = str_expr2
    def main(self): return self._logic_op(".__eq__")
    def _logic_op(self, func_name):
        if self.str_expr1: self.str_expr1.ppssa_ctx = self.ppssa_ctx; self.str_expr1.autocomplete(); self.ppssa_ctx = self.str_expr1.ppssa_ctx
        if self.str_expr2: self.str_expr2.ppssa_ctx = self.ppssa_ctx; self.str_expr2.autocomplete(); self.ppssa_ctx = self.str_expr2.ppssa_ctx
        lhs, rhs = self.str_expr1.output, self.str_expr2.output
        target = f"mask_{self.compile_ctx.get_unique_id()}" if hasattr(self.compile_ctx, 'get_unique_id') else "mask_str_op"
        self.ppssa_ctx = self.ppssa_ctx.add_op(target_var=target, func_name=func_name, args=[lhs, rhs])
        self.output = target
        return True
    def generate(self): pass

class str_neq_expr(str_eq_expr):
    def main(self): return self._logic_op(".__ne__")
    
class binary_bool_logic(BaseNode):
    def __init__(self, compile_ctx, parent=None, bool_logic_expr1=None, bool_operator=None, bool_logic_expr2=None):
        super().__init__(compile_ctx, parent)
        self.bool_logic_expr1 = bool_logic_expr1
        self.bool_operator = bool_operator
        self.bool_logic_expr2 = bool_logic_expr2

    def main(self):
        if self.bool_logic_expr1: 
            self.bool_logic_expr1.ppssa_ctx = self.ppssa_ctx
            self.bool_logic_expr1.autocomplete()
            self.ppssa_ctx = self.bool_logic_expr1.ppssa_ctx
            
        if self.bool_logic_expr2:
            self.bool_logic_expr2.ppssa_ctx = self.ppssa_ctx
            self.bool_logic_expr2.autocomplete()
            self.ppssa_ctx = self.bool_logic_expr2.ppssa_ctx

        lhs = self.bool_logic_expr1.output
        rhs = self.bool_logic_expr2.output
        op_token = self.bool_operator.output if hasattr(self.bool_operator, 'output') else self.bool_operator
        
        op_str = str(op_token).upper()
        func_name = ".__and__"
        if "OR" in op_str: func_name = ".__or__"
        elif "XOR" in op_str: func_name = ".__xor__"
        
        target = f"mask_{self.compile_ctx.get_unique_id()}" if hasattr(self.compile_ctx, 'get_unique_id') else "mask_logic"
        self.ppssa_ctx = self.ppssa_ctx.add_op(target_var=target, func_name=func_name, args=[lhs, rhs])
        self.output = target
        return True
    def generate(self): pass

class negation_bool_logic(BaseNode):
    def __init__(self, compile_ctx, parent=None, bool_logic_expr1=None):
        super().__init__(compile_ctx, parent)
        self.bool_logic_expr1 = bool_logic_expr1
    def main(self):
        if self.bool_logic_expr1:
            self.bool_logic_expr1.ppssa_ctx = self.ppssa_ctx
            self.bool_logic_expr1.autocomplete()
            self.ppssa_ctx = self.bool_logic_expr1.ppssa_ctx
        arg = self.bool_logic_expr1.output
        target = f"mask_{self.compile_ctx.get_unique_id()}" if hasattr(self.compile_ctx, 'get_unique_id') else "mask_not"
        self.ppssa_ctx = self.ppssa_ctx.add_op(target_var=target, func_name=".__invert__", args=[arg]) 
        self.output = target
        return True
    def generate(self): pass

class bool_operator(BaseNode):
    def __init__(self, compile_ctx, parent=None, val=None):
        super().__init__(compile_ctx, parent)
        self.val = val
    def main(self):
        # Fallback if val is missing due to transformer skipping keywords
        self.output = "AND" 
        return True
    def generate(self): pass

class logic_expr(PipeNode): pass
class bool_logic_expr(PipeNode): pass
class compound_bool_logic(PipeNode): pass

class num_expr(PipeNode): pass
class str_expr(PipeNode): pass
class str_expr1(PipeNode): pass
class str_expr2(PipeNode): pass
class bool_logic_expr1(PipeNode): pass
class bool_logic_expr2(PipeNode): pass

# Plan 43 Phase 1 — FOL Grammar AST Node Classes
class fol_stmt_tail(PipeNode): pass
class fol_ident(PipeNode): pass
class var_int_type(PipeNode): pass
class var_float_type(PipeNode): pass
class var_str_type(PipeNode): pass
class let_with_clause(PipeNode): pass
class fol_let_rhs(PipeNode): pass
class domain_with_clause(PipeNode): pass
class domain_spec(PipeNode): pass
class domain_typed_spec(PipeNode): pass
class domain_type_spec(PipeNode): pass
class domain_check_body(PipeNode): pass
class relation_with_clause(PipeNode): pass
class predicate_with_clause(PipeNode): pass
class typed_param_list(PipeNode): pass
class typed_param(PipeNode): pass
class predicate_body(PipeNode): pass
class cast_bool_declaration_at_threshold(PipeNode): pass
class cast_fuzzy_declaration_at_threshold(PipeNode): pass
class fol_quantifier_expr(PipeNode): pass
class for_all_expr(PipeNode): pass
class there_exists_expr(PipeNode): pass
class fol_quant_body(PipeNode): pass
class fol_using_quant(PipeNode): pass
class fol_domain_quant(PipeNode): pass
class fol_quant_guard(PipeNode): pass
class fol_formula(PipeNode): pass
class fol_negation_expr(PipeNode): pass
class not_true_expr(PipeNode): pass
class not_false_expr(PipeNode): pass
class in_subquery_expr(PipeNode): pass
class schema_with_clause(PipeNode): pass
class schema_col_list(PipeNode): pass
class schema_col_binding(PipeNode): pass
class schema_col_type(PipeNode): pass
class configured_stmts(PipeNode): pass
class exists_subquery_expr(PipeNode): pass
class quantified_subquery_expr(PipeNode): pass

# Plan 43b Phase 0 — HOL Grammar AST Node Classes
class define_type_clause(PipeNode): pass
class define_function_clause(PipeNode): pass
class define_function_body(PipeNode): pass
class hol_type_param_list(PipeNode): pass
class hol_type_expr(PipeNode): pass
class hol_func_type(PipeNode): pass
class hol_named_type(PipeNode): pass
class hol_type_args(PipeNode): pass
class hol_type_list(PipeNode): pass
class lambda_expr(PipeNode): pass
class lambda_brac_or_call(PipeNode): pass
class ho_call_suffix(PipeNode): pass
class fol_domain_tail(PipeNode): pass
class fol_domain_named_tail(PipeNode): pass
class hol_family_quant_fn(PipeNode): pass
class hol_for_all_expr(PipeNode): pass
class hol_there_exists_expr(PipeNode): pass
class hol_callable_list(PipeNode): pass
class hol_callable_item(PipeNode): pass
class udf_call_suffix(PipeNode): pass
class kword_define_type(PipeNode): pass
class kword_define_function(PipeNode): pass
class kword_returns(PipeNode): pass
class kword_lambda(PipeNode): pass
class kword_for_all_ho(PipeNode): pass
class kword_there_exists_ho(PipeNode): pass



