import pytest
from ursinas_core import CTX, BaseDF

def test_base_df_creation():
    ctx = CTX()
    df = BaseDF(ctx=ctx, cols=['a', 'b'], types=['int', 'float'], db_name='test_db')
    
    assert df.id is not None
    assert df.id in ctx.hash_table
    assert df.cols == ['a', 'b']
    assert df.types == ['int', 'float']
    assert df.db_name == 'test_db'

def test_base_df_select():
    ctx = CTX()
    df = BaseDF(ctx=ctx, cols=['a', 'b', 'c'], types=['int', 'float', 'str'])
    
    df_sel = df.select(['a', 'c'])
    assert df_sel.cols == ['a', 'c']
    assert df_sel.types == ['int', 'str']
    
    assert df_sel.prev_ops.op_type == 'select'
    assert df_sel.prev_ops.inputs == [df.id]

def test_base_df_rename():
    ctx = CTX()
    df = BaseDF(ctx=ctx, cols=['a', 'b'], types=['int', 'float'])
    
    df_ren = df.rename(['x', 'y'])
    assert df_ren.cols == ['x', 'y']
    assert df_ren.id == df.id # Rename preserves ID
    
    df_ren2 = df.rename({'a': 'z'})
    assert df_ren2.cols == ['z', 'b']

def test_base_df_op():
    ctx = CTX()
    df1 = BaseDF(ctx=ctx, cols=['a'], types=['int'])
    df2 = BaseDF(ctx=ctx, cols=['b'], types=['int'])
    
    df_add = df1.op('add', df2)
    assert df_add.prev_ops.op_type == 'binary_op'
    assert df_add.prev_ops.func_name == 'add'
    assert df_add.prev_ops.inputs == [df1.id, df2.id]

def test_base_df_unary_op():
    ctx = CTX()
    df = BaseDF(ctx=ctx, cols=['a'], types=['float'])
    
    df_relu = df.unary_op('relu')
    assert df_relu.prev_ops.op_type == 'unary_op'
    assert df_relu.prev_ops.func_name == 'relu'
    assert df_relu.prev_ops.inputs == [df.id]
