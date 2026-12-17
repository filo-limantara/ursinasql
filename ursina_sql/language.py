from lark import Lark, Tree, Token, Transformer, v_args
import os
import copy
import json
from typing import Optional

# EXIST ?
# SYSCAT / SYSINFO ?

# LAG() over () / LEAD() over () / row_number / rank / dense_rank / sum, etc [3rd party function]

# TODO: FOR SYSTEM_TIME BETWEEN '9999-12-31' AND '9999-12-31'
# TODO: PIVOT
# with Produce AS (
#   SELECT 'Kale' as product, 51 as sales, 'Q1' as quarter UNION ALL
#   SELECT 'Kale', 23, 'Q2' UNION ALL
#   SELECT 'Kale', 45, 'Q3' UNION ALL
#   SELECT 'Kale', 3, 'Q4' UNION ALL
#   SELECT 'Apple', 77, 'Q1' UNION ALL
#   SELECT 'Apple', 0, 'Q2' UNION ALL
#   SELECT 'Apple', 25, 'Q3' UNION ALL
#   SELECT 'Apple', 2, 'Q4')
# SELECT * FROM
#   (SELECT product, sales, quarter FROM Produce)
#   PIVOT(SUM(sales) FOR quarter IN ('Q1', 'Q2', 'Q3', 'Q4'))

# NTH, ANY_VALUE, etc does not get into the system because it can be implemented as 3rd party function

# TODO crontab expression: 1. More Fixed Values 2.f-string 3. More English Friendly Syntax as alternative
# https://crontab.guru/#15_*/2_*_1,6_* : give explanations rather than cron as alternative?

# FUZZY LOGIC?

def pretty_print(x): return print(json.dumps(x, indent=2));

def open_file(filename)->str:
    basename = os.path.basename(filename)
    # Check 1: Colocated in the same directory as language.py (e.g. ursina_sql/ursinasql.lark)
    local_path = os.path.join(os.path.dirname(__file__), basename)
    if os.path.isfile(local_path):
        with open(local_path, 'r', encoding='utf-8') as file:
            return file.read()
    # Check 2: Relative to language.py (e.g. '../ursinasql.lark')
    filepath = os.path.join(os.path.dirname(__file__), filename)
    if os.path.isfile(filepath):
        with open(filepath, 'r', encoding='utf-8') as file:
            return file.read()
    # Check 3: Current working directory
    if os.path.isfile(basename):
        with open(basename, 'r', encoding='utf-8') as file:
            return file.read()
    # Check 4: Check if loaded via zipimport or PEP 302 loader (wheel / archive / frozen)
    loader = globals().get('__loader__')
    if loader is not None and hasattr(loader, 'get_data'):
        for candidate in [
            os.path.join(os.path.dirname(__file__), basename).replace('\\', '/'),
            f"ursina_sql/{basename}",
            basename,
            filename.replace('\\', '/')
        ]:
            try:
                data = loader.get_data(candidate)
                if data:
                    return data.decode('utf-8')
            except Exception:
                pass
    with open(local_path, 'r', encoding='utf-8') as file:
        file_contents = file.read()
    return file_contents

def parse_fnf_cfg(cfg_str, cfg_extension_str, start_variable='start'):
    fnf_validator_grammar = r'''
        // Start rule - the top-level rule of a grammar
        start: rule_list

        // A list of rules separated by newlines : all rules must be unique
        rule_list: ("\n")* rule (("\n")* rule)*

        // @tag[...] decorator to contain rules metadata such as handler, etc
        tag_expr : open_tag tag_body close_tag
        tag_body : tag_rule tag_rule*
        tag_rule : tag_key ":" tag_value
        tag_key : CNAME
        tag_value : CNAME
        open_tag : /[\n]\/\/[@]tag[[]/
        close_tag : /[]][^\n]*/

        // A rule consists of a non-terminal followed by a production
        rule: tag_clause non_terminal ":" production
        tag_clause : tag_expr | blank

        // Production is divided into terminal and non-terminal specific sub-productions
        production : terminal_production | non_terminal_production_coll | non_terminal_production_seq | blank

        // Productions involving terminal strings (any possible string value)
        terminal_production: STRING ("|" STRING)*

        // Non-terminal: a valid CNAME (e.g., A, myVar, myVar_123) : all param names must be unique 
        // this form is okay because it is equivalent to list of params
        non_terminal_production_seq: finite_seq | infinite_seq | infinite_seqv2
        finite_seq : STRING* non_terminal STRING* (STRING* non_terminal STRING*)*
        infinite_seq : non_terminal "(" STRING* non_terminal ")" "*"
        infinite_seqv2 : non_terminal "(" non_terminal* non_terminal ")" "*"
        
        // this form will automatically select on of all possible production types
        non_terminal_production_coll : non_terminal next_non_terminal_production_coll
        next_non_terminal_production_coll : ("|"("\n")?) non_terminal_production_coll
            | ("|"("\n")?)
            | blank

        blank : 

        non_terminal : CNAME
        
        CNAME : /[a-zA-Z_][a-zA-Z0-9_]*/

        // STRING: matches any quoted string value, e.g., "abc", 'xyz'
        STRING: /"[^"]*"|'[^']*'/

        // NEWLINE: matches line breaks
        NEWLINE: /[\n]+/

        // Whitespace: ignore spaces and tabs
        %ignore /[ \t]+/
        %ignore NEWLINE

        // Ignore comments that start with // or /* */
        COMMENT : /\/\/(?!@tag\[)[^\n]*/
        // COMMENT : /\/\/[^\n]*/
        %ignore COMMENT
    '''

    # Creating the Lark parser
    parser = Lark(fnf_validator_grammar, start = start_variable)
    meta_cfg_parse_tree = None
    try: 
        meta_cfg_parse_tree = parser.parse(cfg_str) #valid Filo Normal Form
    except Exception as e: 
        raise Exception('Not a Filo Normal Form')

    new_lark_grammar = rf"""
        {cfg_str}
        
        {cfg_extension_str}
    """
    try:
        # Must also a valid Lark grammar string
        Lark(new_lark_grammar, start = start_variable)
        return meta_cfg_parse_tree
    except Exception as e:
        raise Exception(str(e))

def merge_list_of_dicts(list_of_dicts):
    return dict(item for d in list_of_dicts for item in d.items())

class FNFTransfomer(Transformer):
    def start(self, items):
        
        # backtrack transformation
        code_tree = {'type': 'start', 'rule_list': items[0]};
        
        # generate template source code from ret
        
        # finalize return
        ret = code_tree
        
        return ret

    def rule_list(self, items):
        #validate list of rules
        rule_dict = {};
        for item in items:
            rule_name = item['argv']['non_terminal']['argv']['val']
            if rule_name in rule_dict.keys(): raise Exception(f'duplicate rule {rule_name}')
            
        return {'type': 'rule_list', 'rules': items} # rules : list of rules
    
    def tag_clause(self, items): return merge_list_of_dicts([x for x in items[0] if x is not None]) if items[0] is not None else None
    def tag_expr(self, items): return items #tag_body
    def tag_body(self, items): return items[0]
    def tag_rule(self, items): return {items[0] : items[1]}
    def tag_key(self, items): return items[0]
    def tag_value(self, items): return items[0]
    def open_tag(self, items): return
    def close_tag(self, items): return

    def py_clause(self, items): return merge_list_of_dicts([x for x in items[0] if x is not None]) if items[0] is not None else None
    def py_expr(self, items): return items #tag_body
    def py_body(self, items): return items[0]
    def py_rule(self, items): return {items[0] : items[1]}
    def py_key(self, items): return items[0]
    def py_value(self, items): return items[0]
    def open_py(self, items): return
    def close_py(self, items): return

    def rule(self, items): 
        # if len(items)==0:
        #     ret = {'type': 'rule', 'argv': None}
        # else:
        #     if items[0] is None : ret = {'type': 'production', 'argv': None}            
        #     else: # each sub-type automatically have different name/type 
        #         ret = {'type': 'rule.'+items[0]['type'], 'argv': {"val":items[0]}} 
        # # terminal_production | non_terminal_production_coll | non_terminal_production_seq | blank
        # return ret
        ret = {'type': 'rule', "meta":items[0], 'argv':{'non_terminal': items[1], 'production': items[2]}}
        return ret;
        
    # def actual_rule(self,items): #OK
    #     ret = {'type': 'actual_rule', 'argv':{'non_terminal': items[0], 'production': items[1]}}
    #     return ret;

    # def comment(self,items): #OK
    #     ret = {'type': 'comment', 'argv':None}
    #     return ret;
    
    def production(self, items): #OK
        if len(items)==0:
            ret = {'type': 'production', 'argv': None}
        else:
            if items[0] is None : ret = {'type': 'production', 'argv': None}            
            else: # each sub-type automatically have different name/type 
                ret = {'type': 'production.'+items[0]['type'], 'argv': {"val":items[0]}} 
        # terminal_production | non_terminal_production_coll | non_terminal_production_seq | blank
        return ret

    def blank(self, items): return None #OK
    
    def terminal_production(self, items): #OK
        return {'type': 'terminal_production', "argv":{'val': items}}

    def non_terminal_production_seq(self, items): #OK
        if len(items)==0:
            ret = {'type': 'non_terminal_production_seq', 'argv': None}
        else:
            if items[0] is None : ret = {'type': 'production', 'argv': None}            
            else: # each sub-type automatically have different name/type 
                ret = {'type': 'non_terminal_production_seq.'+items[0]['type'], 'argv': {"val":items[0]}} 
        # terminal_production | non_terminal_production_coll | non_terminal_production_seq | blank
        return ret
    
    def finite_seq(self, items):  #OK
        argv_dict = {}
        for item in items:
            #print(item);
            if type(item)==str: continue; #print(items);
            # if args already exist on dictionary then throw error
            # register each args and argv from items
            _type = item['argv']['val']
            if(_type in argv_dict.keys()): raise Exception(f"args '{_type}' not allowed; already exist previously!")
            argv_dict[_type] = item
        ret = {'type': 'finite_seq', 'argv': argv_dict}
        return ret
    
    def infinite_seq(self, items):
        non_terminal_name_cache = []
        for item in items:
            if(type(item)==dict):
                non_terminal_name_cache.append(item['argv']['val'])
        
        # Keep unique items in order
        seen = set()
        unique_ordered = [x for x in non_terminal_name_cache if not (x in seen or seen.add(x))]
        
        return {"type":"infinite_seq", 'argv':{"val":self.non_terminal([unique_ordered[0]])}}
    
    def infinite_seqv2(self, items):
        #print(items);
        #die()
        non_terminal_name_cache = []
        for item in items:
            if(type(item)==dict):
                non_terminal_name_cache.append(item['argv']['val'])
                
        # Keep unique items in order
        seen = set()
        unique_ordered = [x for x in non_terminal_name_cache if not (x in seen or seen.add(x))]

        return {
            "type":"infinite_seqv2", 'argv':{
                "sep" : self.non_terminal([unique_ordered[1]]),
                "val" : self.non_terminal([unique_ordered[0]])
            }
        };
    
    def non_terminal_production_coll(self, items): #OK each sub-type automatically have different name/type 
        ret = {
            'type': 'non_terminal_production_coll', 
            'argv': {
                "non_terminal":items[0], 
                "next_non_terminal_production_coll":items[1]
            }
        }
        return ret
    
    def next_non_terminal_production_coll(self, items): #OK
        if len(items)==0:
            ret = None;
        else:
            ret = {
                'type': 'next_non_terminal_production_coll', 
                "argv":{'non_terminal_production_coll': items}
            }
        return ret
    
    def non_terminal(self, items): #OK
        ret = {'type': 'non_terminal', "argv":{'val': items[0]}}
        return ret

    def STRING(self, items): return str(items) #OK

    def CNAME(self, items): return str(items) #OK

class fnf_processor():

    class start():
        def __init__(self, rule_list : list):
            pass

# {'type': 'rule', "meta":items[0], 'argv':{'non_terminal': items[1], 'production': items[2]}}
    class rule():
        def __init__(self, meta:dict, non_terminal:str, production):
            pass

# {'type': 'production.terminal_production', 'argv': {"val":items[0]}}
    class production_terminal_production():
        def __init__(self, val) :
            pass

# {'type': 'production.non_terminal_production_coll', 'argv': {"val":items[0]}}
    class production_non_terminal_production_coll():
        def __init__(self, val) :
            pass

# {'type': 'production.non_terminal_production_seq', 'argv': {"val":items[0]}}
    class production_non_terminal_production_seq():
        def __init__(self, val) :
            pass

# {'type': 'terminal_production', "argv":{'val': items}}
    class terminal_production():
        def __init__(self, val) :
            pass        

# {'type': 'non_terminal_production_seq.finite_seq', 'argv': {"val":items[0]}}
    class non_terminal_production_seq_finite_seq():
        def __init__(self, val) :
            pass  

# {'type': 'non_terminal_production_seq.infinite_seq', 'argv': {"val":items[0]}}
    class non_terminal_production_seq_infinite_seq():
        def __init__(self, val) :
            pass  

# {'type': 'non_terminal_production_seq.infinite_seqv2', 'argv': {"val":items[0]}}
    class non_terminal_production_seq_infinite_seqv2():
        def __init__(self, val) :
            pass  

# {'type': 'finite_seq', 'argv': argv_dict}
    class finite_seq():
        def __init__(self, argv:dict) :
            pass  

# {'type': 'infinite_seq', 'argv':{"val":self.non_terminal(non_terminal_name_cache)}}
    class infinite_seq():
        def __init__(self, val:dict) :
            pass 

# {'type': 'non_terminal', "argv":{'val': items[0]}}
    class non_terminal():
        def __init__(self, val:dict) :
            self.val = val
        def get_name(self): return self.val

# {"type":"infinite_seqv2", 'argv':{
#     "sep" : self.non_terminal([non_terminal_name_cache[0]]),
#     "val" : self.non_terminal([non_terminal_name_cache[1]])}}
    class infinite_seqv2():
        def __init__(self, sep:dict, val:dict) :
            pass 

# {'type': 'non_terminal_production_coll', 'argv': {
#     "non_terminal":items[0], 
#     "next_non_terminal_production_coll":items[1]}}
    class non_terminal_production_coll():
        def __init__(self, non_terminal:dict, next_non_terminal_production_coll:dict) :
            pass

# {'type': 'next_non_terminal_production_coll', 
#     "argv":{'non_terminal_production_coll': items}}
    class next_non_terminal_production_coll():
        def __init__(self, non_terminal:dict, argv:dict) :
            pass

def is_nested_class(outer_cls, name: str) -> bool:
    return name in outer_cls.__dict__ and isinstance(outer_cls.__dict__[name], type)

def fnf_cfg_to_bootstrap(fnf_cfg, folder_path, write=True): # bootstrap a project folder
    
    def merge_ignore_conflicts(d1, d2):
        return {**d1, **d2}  # d2 overwrites d1 on conflicts

    curr_root = copy.deepcopy(fnf_cfg)
    classname_cache = {}

    def upsert_folder(folder_path) : os.makedirs(folder_path, exist_ok=True)
    def upsert_file(file_path, content) :
        # 1. Still create the directory if it's missing
        os.makedirs(os.path.dirname(file_path), exist_ok=True)

        # 2. Only write if the file DOES NOT exist
        if not os.path.exists(file_path):
            with open(file_path, "w") as f:
                f.write(content)
            print(f"Writing: {file_path}.")
        else:
            pass
            # print(f"Skipping: {file_path} already exists.")

    # Create folder if it doesn't exist
    if write : upsert_folder(folder_path)
    _type = curr_root.get('type')
    assert not _type is None, f"type is None at {fnf_cfg}"
    assert not _type in(list(classname_cache.keys())) , f"duplicate type declaration {_type}"
    classname_cache[_type] = {
        "file_path" : f"{folder_path}/{_type}.py",
        "content" : (f"""class {_type}() : \n""" 
        + "  def __init__(self): \n"
        + "    pass"
        )
    }

    # recursively proses fnf_cfg at fnf_cfg_to_bootstrap ?
    if _type == 'start':
        
        _rule_list = curr_root.get('rule_list')
        assert not _rule_list is None, f"rule_list is None at {fnf_cfg}"
        
        _rules = _rule_list.get('rules')
        assert not _rules is None, f"_rules is None at {fnf_cfg}"
        assert type(_rules) == list, f"_rules is not a list at {fnf_cfg}"
        
        for new_root in _rules:
            rule_ret = fnf_cfg_to_bootstrap(new_root, folder_path, write=False)
            classname_cache = merge_ignore_conflicts(classname_cache, rule_ret)

    if _type == 'rule':
        assert not curr_root.get('argv') is None, f"rule's argv cannot be None, {curr_root}"
        assert not curr_root['argv'].get('non_terminal') is None, f"rule's non_terminal cannot be None, {curr_root}"
        assert not curr_root['argv'].get('production') is None, f"rule's production cannot be None, {curr_root}"

        _non_terminal = fnf_processor.non_terminal(
            **(curr_root['argv'].get('non_terminal').get('argv'))
        ).get_name()

        # Extract arguments from production
        production = curr_root['argv']['production']
        args = []
        
        def get_args(p):
            if p is None: return []
            ptype = p.get('type', '')
            if ptype == 'production.terminal_production':
                return ['val']
            if ptype == 'production.non_terminal_production_coll':
                return ['val']
            if ptype.startswith('production.non_terminal_production_seq'):
                v = p['argv']['val'] # result of non_terminal_production_seq
                vtype = v.get('type', '')
                v2 = v['argv']['val'] # result of finite_seq / infinite_seq / etc
                itype = v2.get('type', '')
                if itype == 'finite_seq':
                    keys = list(v2['argv'].keys())
                    return [k for k in keys if not k.startswith('kword_')]
                if itype == 'infinite_seq':
                    nt = v2['argv']['val']
                    return ['*' + nt['argv']['val'] + '_list']
                if itype == 'infinite_seqv2':
                    nt = v2['argv']['val']
                    return ['*' + nt['argv']['val'] + '_list']
            return []

        args = get_args(production)
        init_args = ", ".join(args)
        if init_args:
            init_args_str = ", " + init_args
            assignments = []
            for a in args:
                if a.startswith('*'):
                    clean_a = a[1:]
                    assignments.append(f"    self.{clean_a} = list({clean_a})")
                else:
                    assignments.append(f"    self.{a} = {a}")
            init_body = "\n".join(assignments)
        else:
            init_args_str = ""
            init_body = "    pass"

        return {f"{_non_terminal}":{
            "file_path" : f"{folder_path}/{_non_terminal}.py",
            "content" : (f"""class {_non_terminal}() : \n""" 
            + f"  def __init__(self{init_args_str}): \n"
            + f"{init_body}\n"
            + f"  def execute(self, executor):\n"
            + f"    return executor.visit(self)"
            )
        }}

    # finally create all files
    if write:
        init_content = ""
        for _type in classname_cache.keys(): 
            upsert_file(classname_cache[_type]['file_path'], classname_cache[_type]['content'])
            init_content += f"from .{_type} import {_type}\n"
        upsert_file(f"{folder_path}/__init__.py", init_content)
    
    return classname_cache

# this section is for generating the grammar data

cfg_str = open_file('../ursinasql.lark')
# cfg_str = f"""
# //@tag[handler:start]
# start: expr
# expr : expr1 | expr2
# //@tag[handler:start2]
# expr1 : "a"

# expr2 : "c" | "d"
# """

cfg_extension_str = ""

def filter_tree(tree) -> Optional[Tree]:
    if isinstance(tree, Tree):
        # Keep only children that are not `keyword_` prefixed
        if tree.data.startswith("kword_"):
            return None  # Ignore this tree
        # Recursively filter children
        filtered_children = [filter_tree(child) for child in tree.children]
        # Remove `None` entries caused by filtered-out children
        tree.children = [child for child in filtered_children if child is not None]
    return tree

def fnf_cfg_to_lib(fnf_cfg, file_path, write=True): # bootstrap a project file
    
    def merge_ignore_conflicts(d1, d2):
        return {**d1, **d2}  # d2 overwrites d1 on conflicts

    curr_root = copy.deepcopy(fnf_cfg)
    classname_cache = {}

    def upsert_file(file_path, content) :
        with open(file_path, "w") as f:
            f.write(content)
        print(f"Writing: {file_path}.")

    # set default content, before adding more
    content = """
import copy
from typing import Optional, List, Dict, Any

class BaseNode():
    def __init__(self, compile_ctx:Union[Any,None]=None, parent:Union[Any,None]=None):
        
        self.compile_ctx = compile_ctx
        self.parent = parent
        
        # set args as self attributes
        # for i, arg in enumerate(args): setattr(self, f"{i}", arg)
        
        self.output = None # ursina_torch's pp.DataFrame variable

    def set_parent(self, parent:Union[Any,None]):
        self.parent = parent

    def set_compile_ctx(self, compile_ctx:Union[Any,None]):
        self.compile_ctx = compile_ctx

    def get_parent(self):
        return self.parent

    def get_compile_ctx(self):
        return self.compile_ctx

    # basic autocomplete to fully determine compilation information
    def autocomplete(self):

        # autocomplete all attibutes except parent and compile_ctx
        completed_flag = True
        for attr in self.__dict__: 
            if attr not in ['parent', 'compile_ctx']: 
                completed_flag = completed_flag and self.__dict__[attr].autocomplete()

        # autocomplete yourself
        completed_flag = self.main(completed_flag)

        return completed_flag

    # final rendering of code (supposed to be one pass child-parent only)
    def compile(self):

        # compile all attibutes except parent and compile_ctx
        for attr in self.__dict__: 
            if attr not in ['parent', 'compile_ctx']: 
                self.__dict__[attr].compile()

        # compile yourself
        self.generate()
        return self.output

    def main(self): # this needs to be implemented for each class
        raise NotImplementedError("main() must be implemented for each class")

    def generate(self): # this needs to be implemented for each class
        raise NotImplementedError("generate() must be implemented for each class")

class PipeNode(BaseNode) : # this node actually just pass the value up
  def __init__(self, compile_ctx, parent:Union[Any,None]=None, val:Union[Any,None]=None ): 
    super().__init__(compile_ctx, parent)
    self.val = val
  def main(self, completed_flag_children:bool): return completed_flag_children # just pass the flag up
  def generate(self): self.output = self.val.output # just pass the value up

"""
     
    _type = curr_root.get('type')    
    assert not _type is None, f"type is None at {fnf_cfg}"
    assert not _type in(list(classname_cache.keys())) , f"duplicate type declaration {_type}"
    classname_cache[_type] = {
        "content" : (f"""\nclass {_type}(BaseNode) : \n""" 
        + "  def __init__(self): \n"
        + "    super().__init__(val)\n"
        + "    raise NotImplementedError(\"__init__ not implemented\") #TODO: implement __init__"
        )
    }

    # recursively proses fnf_cfg at fnf_cfg_to_bootstrap ?
    if _type == 'start':
        
        _rule_list = curr_root.get('rule_list')
        assert not _rule_list is None, f"rule_list is None at {fnf_cfg}"
        
        _rules = _rule_list.get('rules')
        assert not _rules is None, f"_rules is None at {fnf_cfg}"
        assert type(_rules) == list, f"_rules is not a list at {fnf_cfg}"
        
        for new_root in _rules:
            rule_ret = fnf_cfg_to_lib(new_root, file_path, write=False)
            classname_cache = merge_ignore_conflicts(classname_cache, rule_ret)

    if _type == 'rule':
        assert not curr_root.get('argv') is None, f"rule's argv cannot be None, {curr_root}"
        assert not curr_root['argv'].get('non_terminal') is None, f"rule's non_terminal cannot be None, {curr_root}"
        assert not curr_root['argv'].get('production') is None, f"rule's production cannot be None, {curr_root}"

        _non_terminal = fnf_processor.non_terminal(
            **(curr_root['argv'].get('non_terminal').get('argv'))
        ).get_name()

        # Extract arguments from production
        production = curr_root['argv']['production']
        args = []
        
        def get_args(p):
            if p is None: return []
            ptype = p.get('type', '')
            if ptype == 'production.terminal_production':
                return ['val']
            if ptype == 'production.non_terminal_production_coll':
                return ['val']
            if ptype.startswith('production.non_terminal_production_seq'):
                v = p['argv']['val'] # result of non_terminal_production_seq
                vtype = v.get('type', '')
                v2 = v['argv']['val'] # result of finite_seq / infinite_seq / etc
                itype = v2.get('type', '')
                if itype == 'finite_seq':
                    keys = list(v2['argv'].keys())
                    return [k for k in keys if not k.startswith('kword_')]
                if itype == 'infinite_seq':
                    nt = v2['argv']['val']
                    return ['*' + nt['argv']['val'] + '_list']
                if itype == 'infinite_seqv2':
                    nt = v2['argv']['val']
                    return ['*' + nt['argv']['val'] + '_list']
            return []

        args = get_args(production)
        args_init = copy.deepcopy(args)
        
        is_pipe_node = False

        for i in range(len(args_init)):
            if args_init[i] == 'val':
                is_pipe_node = True
                args_init[i] = f"{args_init[i]}:Union[Any,None]=None "
            elif args_init[i].startswith('*'):
                clean_a = args_init[i][1:-5]
                args_init[i] = f"{args_init[i]}:Union[list[{clean_a}],None]=None "
            else: args_init[i] = f"{args_init[i]}:Union[{args_init[i]},None]=None "

        if is_pipe_node:
            return {f"{_non_terminal}":{ 
                "content" : f"""class {_non_terminal}(PipeNode) : pass\n"""
            }}

        init_args = ", ".join(args_init)
        if init_args:
            init_args_str = ", " + init_args
            assignments = []
            for a in args:
                if a.startswith('*'):
                    clean_a = a[1:]
                    assignments.append(f"    self.{clean_a} = list({clean_a})")
                else:
                    assignments.append(f"    self.{a} = {a}")
            init_body = "\n".join(assignments)
        else:
            init_args_str = ""
            init_body = "    pass"

        if len(init_args_str) > 0:
            init_args_str = "\n    "+init_args_str
        return {f"{_non_terminal}":{
            "content" : (f"""\nclass {_non_terminal}(BaseNode) : \n""" 
            + f"  def __init__(self, compile_ctx, parent:Union[Any,None]=None{init_args_str}): \n"
            + f"    super().__init__(compile_ctx, parent)\n"
            + f"{init_body}\n"
            + f"  def main(self):\n"
            + f"    raise NotImplementedError(\"main() must be implemented for {_non_terminal} class\")\n"
            + f"  def generate(self):\n"
            + f"    raise NotImplementedError(\"generate() must be implemented for {_non_terminal} class\")\n"
            )
        }}

    # finally write all content inside the files
    for _type in classname_cache.keys():
        if _type[0:6] == 'kword_': continue
        content += classname_cache[_type]['content']

    # Create folder if it doesn't exist
    if write : upsert_file(file_path, content)
    return content

# meta_cfg_parse_tree = parse_fnf_cfg(cfg_str, cfg_extension_str)
# fnf_cfg = FNFTransfomer().transform(meta_cfg_parse_tree)

# create / update bootstrap project files disabled, do not enable at any cost
# fnf_cfg_to_bootstrap(fnf_cfg = fnf_cfg, folder_path = 'ursinasqllib')
# fnf_cfg_to_lib(fnf_cfg = fnf_cfg, file_path = 'ursinasqllib.py', write=True)
# die()


_global_parser = None

def _find_table_source(node):
    if isinstance(node, Tree):
        if node.data == 'table_source':
            return node
        for ch in node.children:
            found = _find_table_source(ch)
            if found is not None:
                return found
    return None


def _has_bare_outer_alias(ts_node) -> bool:
    if not isinstance(ts_node, Tree):
        return False
    for ch in ts_node.children:
        if isinstance(ch, Tree) and ch.data == 'table_alias':
            has_as = any(isinstance(c, Tree) and c.data == 'kword_as' for c in ch.children)
            if has_as:
                return False
            for c in ch.children:
                if isinstance(c, Token) and c.type in ('CNAME', 'ALIAS_NAME') and c.value.upper() == 'OUTER':
                    return True
    return False


def _validate_no_bare_outer_join(tree) -> None:
    if not isinstance(tree, Tree):
        return
    for ts_list in tree.iter_subtrees():
        if ts_list.data != 'table_sources':
            continue
        prev_ts = _find_table_source(ts_list.children[0]) if ts_list.children else None
        for ch in ts_list.children[1:]:
            if not (isinstance(ch, Tree) and ch.data == 'join_clauses'):
                continue
            join_expr = ch.children[0] if ch.children and isinstance(ch.children[0], Tree) else ch
            for jte in join_expr.children:
                if not isinstance(jte, Tree):
                    continue
                inner = jte.children[0] if jte.children else None
                if isinstance(inner, Tree) and inner.data == 'simple_join_clause' and _has_bare_outer_alias(prev_ts):
                    raise ValueError(
                        "Bare OUTER JOIN is ambiguous; use LEFT OUTER JOIN, RIGHT OUTER JOIN, FULL OUTER JOIN, ANTI OUTER JOIN, or EXCLUSIVE JOIN."
                    )
                prev_ts = _find_table_source(inner)


def parse_sql(sql: str, registry=None) -> Optional[Tree]:
    global _global_parser
    if _global_parser is None:
        _global_parser = Lark(f"{cfg_str}\n{cfg_extension_str}", start='start', parser='lalr')
    
    tree = _global_parser.parse(sql)
    _validate_no_bare_outer_join(tree)
    
    if registry is not None:
        for node in tree.iter_subtrees():
            if node.data == 'udf_expr':
                func_node = node.children[0]
                if func_node.data == 'udf_function':
                    func_name = ".".join(
                        t.value for t in func_node.scan_values(lambda v: isinstance(v, Token) and v.type != 'DOT')
                    )
                    if func_name in registry and getattr(registry[func_name], 'udf_type', None) == 'udaf':
                        node.data = 'udaf_expr'
                        func_node.data = 'udaf_function'

    
    # Hook for test coverage metrics
    try:
        from .coverage import log_grammar_coverage
        log_grammar_coverage(sql, tree)
    except Exception as e:
        # We allow SystemExit to propagate to fail-fast if path is invalid
        import sys
        if isinstance(e, SystemExit):
            raise
        pass
        
    tree = filter_tree(tree)
    return tree