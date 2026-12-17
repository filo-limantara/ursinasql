"""Plan 43 Phase 5 Capstone — W3C OWL 2 RL/EL (#184), OWL 2 DL (#185), Neuro-Symbolic KG LTN (#186), & Audit."""

from __future__ import annotations

import hashlib
from pathlib import Path
import textwrap

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
import sqlglot
import torch
import torch.nn as nn

import ursina_sql.language as ul
import ursinas_dbapi as db
from ursina_sql.executor import _validate_body_lines, _validate_generated_code
from ursina_sql.fol_domains import DomainViolationError
from ursina_sql.fol_types import fol_and, fol_implies, fol_not, fol_quant_agg_tensor
from ursina_sql.ursinasqlv2 import UrsinaSQL
from tests.doc_registry import doc_example


def _assert_sec2_clean(code: str) -> None:
    """Verify SEC-2 generated code safety and ensure zero double-underscore internal names."""
    assert code, "Expected non-empty generated code"
    _validate_generated_code(code)
    lines = code.split("\n")
    body_start, body_end = None, None
    for i, line in enumerate(lines):
        if "__result_var_name__" in line:
            body_end = i
            break
    if body_end is not None:
        for i in range(body_end - 1, -1, -1):
            if lines[i].strip() == "try:":
                body_start = i + 1
                break
    if body_start is not None and body_end is not None and body_start < body_end:
        body = textwrap.dedent("\n".join(lines[body_start:body_end]))
        if body.strip():
            _validate_body_lines(body)
        assert "__fol_" not in body, f"Forbidden dunder FOL identifier in generated body:\n{body}"


# ---------------------------------------------------------------------------
# #184 — W3C OWL 2 RL / EL Materialization (Fixpoint Closure via Recursive FOL)
# ---------------------------------------------------------------------------
@doc_example(
    id="fol.flagship.owl2_materialization",
    layer="layer2_fol",
    section="reference/owl2",
    title="Flagship OWL 2 RL/EL: Fixpoint Materialization via Recursive FOL",
    order=30,
    grammar_rules=["define_relation_stmt"],
    symbols=["connect"],
    summary="Forward-chaining RDFS/OWL 2 RL/EL closures (SubClassOf, Transitive/Symmetric, PropertyChain).",
)
def test_owl2_184_rl_el_materialization_closure_and_cyclic_dedup():
    """#184: Forward-chaining RDFS/OWL 2 RL/EL closures achieve Precision/Recall/F1 == 1.0000 vs exact oracle."""
    # Class IDs: 1=Person, 2=Staff, 3=Physician, 4=Specialist, 5=Cardiologist, 6=Patient, 7=ICU_Patient
    subclass_df = pd.DataFrame({
        "sub_cls": [5.0, 4.0, 3.0, 2.0, 7.0, 6.0],
        "sup_cls": [4.0, 3.0, 2.0, 1.0, 6.0, 1.0],
    })
    # Direct entity types (entities 10..15)
    direct_types_df = pd.DataFrame({
        "ent": [10.0, 11.0, 12.0, 13.0],
        "cls": [5.0, 3.0, 7.0, 6.0],
    })
    # Transitive ReportsTo hierarchy
    reports_df = pd.DataFrame({
        "emp": [10.0, 11.0, 20.0],
        "boss": [11.0, 20.0, 21.0],
    })
    # Symmetric + SubPropertyOf (Leads <= CollaboratesWith) + Transitive cyclic collaboration
    direct_collab_df = pd.DataFrame({"a": [10.0, 11.0], "b": [11.0, 12.0]})
    leads_df = pd.DataFrame({"a": [12.0], "b": [13.0]})
    # PropertyChain: WorksIn o LocatedIn <= WorksAtSite
    works_in_df = pd.DataFrame({"emp": [10.0, 11.0, 20.0], "dept": [100.0, 100.0, 200.0]})
    located_in_df = pd.DataFrame({"dept": [100.0, 200.0], "site": [1000.0, 2000.0]})
    # Domain/Range axioms for ReportsTo: emp is Staff(2), boss is Staff(2)
    domain_range_df = pd.DataFrame({"prop_id": [1.0], "dom_cls": [2.0], "rng_cls": [2.0]})

    # Exact Python OWL 2 RL fixpoint oracle
    sc_edges = {(int(r.sub_cls), int(r.sup_cls)) for r in subclass_df.itertuples()}
    sc_closure = set(sc_edges)
    changed = True
    while changed:
        changed = False
        new = {(a, c) for (a, b) in sc_closure for (b2, c) in sc_closure if b == b2}
        if not new.issubset(sc_closure):
            sc_closure |= new
            changed = True

    rep_closure = {(int(r.emp), int(r.boss)) for r in reports_df.itertuples()}
    changed = True
    while changed:
        changed = False
        new = {(a, c) for (a, b) in rep_closure for (b2, c) in rep_closure if b == b2}
        if not new.issubset(rep_closure):
            rep_closure |= new
            changed = True

    collab_closure = {(int(r.a), int(r.b)) for r in direct_collab_df.itertuples()} | {
        (int(r.a), int(r.b)) for r in leads_df.itertuples()
    }
    changed = True
    while changed:
        changed = False
        sym = {(b, a) for (a, b) in collab_closure}
        trans = {(a, c) for (a, b) in collab_closure for (b2, c) in collab_closure if b == b2}
        added = sym | trans
        if not added.issubset(collab_closure):
            collab_closure |= added
            changed = True

    works_at_oracle = {
        (int(w.emp), int(l.site))
        for w in works_in_df.itertuples()
        for l in located_in_df.itertuples()
        if w.dept == l.dept
    }

    inferred_types_oracle = {(int(r.ent), int(r.cls)) for r in direct_types_df.itertuples()}
    # Domain / Range entailments from ReportsTo (prop_id = 1 -> domain=Staff(2), range=Staff(2))
    for e, b in rep_closure:
        inferred_types_oracle.add((e, 2))
        inferred_types_oracle.add((b, 2))
    # Expand under SubClassOf closure
    inferred_types_oracle |= {
        (ent, sup)
        for (ent, cls) in list(inferred_types_oracle)
        for (sub, sup) in sc_closure
        if cls == sub
    }

    # Express OWL 2 RL/EL rules cleanly in UrsinaSQL
    # --8<-- [start:sql]
    subclass_cte = """
        DEFINE RELATION SubClassOf(sub_cls INT, sup_cls INT) AS (
            SELECT sub_cls, sup_cls FROM SubClassAxioms
            UNION
            SELECT sc.sub_cls, ax.sup_cls FROM SubClassOf sc JOIN SubClassAxioms ax ON sc.sup_cls = ax.sub_cls
        ) MAX_DEPTH 6"""
    # --8<-- [end:sql]
    reports_cte = """
        DEFINE RELATION ReportsClosure(emp INT, boss INT) AS (
            SELECT emp, boss FROM ReportsTo
            UNION
            SELECT rc.emp, rt.boss FROM ReportsClosure rc JOIN ReportsTo rt ON rc.boss = rt.emp
        ) MAX_DEPTH 6"""
    collab_cte = """
        DEFINE RELATION SymCollab(a INT, b INT) AS (
            SELECT a, b FROM DirectCollab
            UNION
            SELECT a, b FROM Leads
            UNION
            SELECT sc.b AS a, sc.a AS b FROM SymCollab sc
            UNION
            SELECT s1.a AS a, s2.b AS b FROM SymCollab s1 JOIN SymCollab s2 ON s1.b = s2.a
        ) MAX_DEPTH 5"""
    works_cte = """
        DEFINE RELATION WorksAtSite(emp INT, site INT) AS (
            SELECT w.emp, l.site FROM WorksIn w JOIN LocatedIn l ON w.dept = l.dept
        )"""
    inferred_ctes = f"""
        {subclass_cte},
        {reports_cte},
        {collab_cte},
        {works_cte},
        SeedTypes AS (
            SELECT ent, cls FROM DirectTypes
            UNION
            SELECT r.emp AS ent, d.dom_cls AS cls FROM ReportsClosure r JOIN DomainRangeAxioms d ON r.emp > -1 WHERE d.prop_id = 1
            UNION
            SELECT r.boss AS ent, d.rng_cls AS cls FROM ReportsClosure r JOIN DomainRangeAxioms d ON r.boss > -1 WHERE d.prop_id = 1
        ),
        InferredTypes AS (
            SELECT ent, cls FROM SeedTypes
            UNION
            SELECT st.ent AS ent, sc.sup_cls AS cls FROM SeedTypes st JOIN SubClassOf sc ON st.cls = sc.sub_cls
        )"""

    def _run_rl_query(with_body: str, tail_sql: str) -> set[tuple[int, int]]:
        q = f"WITH\n{with_body}\n{tail_sql}"
        ul.parse_sql(q)
        conn = db.connect(":memory:")
        conn.register("SubClassAxioms", subclass_df)
        conn.register("DirectTypes", direct_types_df)
        conn.register("ReportsTo", reports_df)
        conn.register("DirectCollab", direct_collab_df)
        conn.register("Leads", leads_df)
        conn.register("WorksIn", works_in_df)
        conn.register("LocatedIn", located_in_df)
        conn.register("DomainRangeAxioms", domain_range_df)
        cur = conn.cursor()
        cur.execute(q)
        _assert_sec2_clean(cur.get_sql_code())
        pdf = cur.to_pandas()
        tuples = [(int(round(row.iloc[0])), int(round(row.iloc[1]))) for _, row in pdf.iterrows()]
        assert len(tuples) == len(set(tuples)), f"Duplicate rows detected in closure: {tuples}"
        return set(tuples)

    got_sc = _run_rl_query(subclass_cte, "SELECT sub_cls, sup_cls FROM SubClassOf")
    got_rep = _run_rl_query(reports_cte, "SELECT emp, boss FROM ReportsClosure")
    got_collab = _run_rl_query(collab_cte, "SELECT a, b FROM SymCollab")
    got_works = _run_rl_query(works_cte, "SELECT emp, site FROM WorksAtSite")
    got_types = _run_rl_query(inferred_ctes, "SELECT ent, cls FROM InferredTypes")

    for name, got, expected in (
        ("SubClassOf", got_sc, sc_closure),
        ("ReportsClosure", got_rep, rep_closure),
        ("SymCollab", got_collab, collab_closure),
        ("WorksAtSite", got_works, works_at_oracle),
        ("InferredTypes", got_types, inferred_types_oracle),
    ):
        tp = len(got & expected)
        prec = tp / len(got) if got else 0.0
        rec = tp / len(expected) if expected else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        assert prec == 1.0, f"{name} precision {prec} != 1.0 (got={got}, exp={expected})"
        assert rec == 1.0, f"{name} recall {rec} != 1.0 (got={got}, exp={expected})"
        assert f1 == 1.0, f"{name} F1 {f1} != 1.0"


# ---------------------------------------------------------------------------
# #185 — W3C OWL 2 DL Axiom Verification & Inconsistency Localization
# ---------------------------------------------------------------------------
def test_owl2_185_dl_axiom_verification_and_inconsistency_localization():
    """#185: Verify DisjointClasses, AllValuesFrom, SomeValuesFrom, FunctionalProperty/Cardinality, & XSD Facets."""
    # Entities:
    #   101: consistent patient (Patient only, 1 primary doc, age=35, code='PT-101')
    #   102: VIOLATES Disjoint(Physician, Patient) AND FunctionalProperty (2 distinct doctors: 50, 51), age=45, code='PT-102'
    #   103: consistent physician (Physician only, not patient, age=50, code='DR-103')
    #   104: patient with 0 primary doctors -> passes <=1 Functional vacuously, fails >=1 min-cardinality, age=150 (BAD!), code='bad' (BAD!)
    persons = pd.DataFrame({
        "id": [101.0, 102.0, 103.0, 104.0],
        "age": [35.0, 45.0, 50.0, 150.0],
        "code": ["PT-101", "PT-102", "DR-103", "bad"],
    })
    physicians = pd.DataFrame({"id": [102.0, 103.0]})
    patients = pd.DataFrame({"id": [101.0, 102.0, 104.0]})
    primary_doc = pd.DataFrame({
        "pid": [101.0, 102.0, 102.0],
        "doc_id": [50.0, 50.0, 51.0],
    })

    # ApprovedOrders & OrderItems (AllValuesFrom: every item in an ApprovedOrder must be VerifiedItem)
    #   201: items {501, 502} both verified -> valid
    #   202: items {501, 599} where 599 unverified -> violates AllValuesFrom
    #   203: 0 items -> vacuously valid AllValuesFrom
    approved_orders = pd.DataFrame({"id": [201.0, 202.0, 203.0]})
    order_items = pd.DataFrame({
        "order_id": [201.0, 201.0, 202.0, 202.0],
        "item_id": [501.0, 502.0, 501.0, 599.0],
    })
    verified_items = pd.DataFrame({"id": [501.0, 502.0]})

    # ActiveProjects & ProjectStaff (SomeValuesFrom: at least one CertifiedLead)
    #   301: has certified lead 103 -> valid
    #   302: has only uncertified member 901 -> violates SomeValuesFrom
    #   303: 0 members -> violates SomeValuesFrom
    active_projects = pd.DataFrame({"id": [301.0, 302.0, 303.0]})
    project_staff = pd.DataFrame({
        "proj_id": [301.0, 301.0, 302.0],
        "emp_id": [901.0, 103.0, 901.0],
    })
    certified_leads = pd.DataFrame({"id": [103.0]})

    # 1. XSD Datatype / Facet verification via DEFINE DOMAIN + DEFINE SCHEMA ON (strict DomainViolationError)
    xsd_strict_sql = """
    DEFINE DOMAIN ValidAge AS INT CHECK (VALUE BETWEEN 0 AND 120);
    DEFINE DOMAIN ValidCode AS VARCHAR(32) CHECK (VALUE WITH PATTERN '^[A-Z]{2}-[0-9]{3}$');
    DEFINE SCHEMA ON Persons (id INT, age ValidAge, code ValidCode);
    SELECT id FROM Persons
    """
    ul.parse_sql(xsd_strict_sql)
    conn_strict = db.connect(":memory:")
    conn_strict.register("Persons", persons)
    cur_strict = conn_strict.cursor()
    with pytest.raises(DomainViolationError) as exc_info:
        cur_strict.execute(xsd_strict_sql)
        cur_strict.to_pandas()
    assert 3 in exc_info.value.violating_indices  # entity 104 (index 3) fails age=150 & code='bad'

    # 2. Witness localization queries across all 5 OWL 2 DL axiom families
    dl_persons_sql = """
    WITH
        DEFINE DOMAIN ValidAge AS INT CHECK (VALUE BETWEEN 0 AND 120),
        DEFINE DOMAIN ValidCode AS VARCHAR(32) CHECK (VALUE WITH PATTERN '^[A-Z]{2}-[0-9]{3}$'),
        DEFINE RELATION PhysicianRel(id INT) AS (SELECT id FROM Physicians),
        DEFINE RELATION PatientRel(id INT) AS (SELECT id FROM Patients)
    SELECT
        p.id AS eid,
        NOT (PhysicianRel(p.id) AND PatientRel(p.id)) AS disj_ok,
        (NOT PatientRel(p.id)) OR FOR ALL (
            PrimaryDoc d1 ON d1.pid = p.id : FOR ALL (
                PrimaryDoc d2 ON d2.pid = p.id : d1.doc_id = d2.doc_id
            )
        ) AS func_doc_ok,
        (NOT PatientRel(p.id)) OR THERE EXISTS (PrimaryDoc d ON d.pid = p.id : d.doc_id > 0) AS min1_doc_ok,
        CHECK_DOMAIN(p.age, ValidAge) AND CHECK_DOMAIN(p.code, ValidCode) AS xsd_ok
    FROM Persons p
    """
    ul.parse_sql(dl_persons_sql)
    conn = db.connect(":memory:")
    conn.register("Persons", persons)
    conn.register("Physicians", physicians)
    conn.register("Patients", patients)
    conn.register("PrimaryDoc", primary_doc)
    conn.register("ApprovedOrders", approved_orders)
    conn.register("OrderItems", order_items)
    conn.register("VerifiedItems", verified_items)
    conn.register("ActiveProjects", active_projects)
    conn.register("ProjectStaff", project_staff)
    conn.register("CertifiedLeads", certified_leads)

    cur = conn.cursor()
    cur.execute(dl_persons_sql)
    _assert_sec2_clean(cur.get_sql_code())
    p_df = cur.to_pandas()

    assert p_df["eid"].tolist() == [101.0, 102.0, 103.0, 104.0]
    # Exact Python SROIQ(D) oracle per entity:
    # 101: disj=T, func=T, min1=T, xsd=T
    # 102: disj=F (Physician+Patient), func=F (docs 50,51), min1=T, xsd=T
    # 103: disj=T, func=T (not patient), min1=T (not patient), xsd=T
    # 104: disj=T, func=T (vacuous <=1 doc), min1=F (0 docs), xsd=F (age=150, code='bad')
    assert [bool(x) for x in p_df["disj_ok"].tolist()] == [True, False, True, True]
    assert [bool(x) for x in p_df["func_doc_ok"].tolist()] == [True, False, True, True]
    assert [bool(x) for x in p_df["min1_doc_ok"].tolist()] == [True, True, True, False]
    assert [bool(x) for x in p_df["xsd_ok"].tolist()] == [True, True, True, False]

    # AllValuesFrom on ApprovedOrders
    all_values_sql = """
    WITH DEFINE RELATION VerifiedRel(id INT) AS (SELECT id FROM VerifiedItems)
    SELECT
        o.id AS oid,
        FOR ALL (OrderItems oi ON oi.order_id = o.id : VerifiedRel(oi.item_id)) AS all_verified_ok
    FROM ApprovedOrders o
    """
    ul.parse_sql(all_values_sql)
    cur.execute(all_values_sql)
    _assert_sec2_clean(cur.get_sql_code())
    o_df = cur.to_pandas()
    assert o_df["oid"].tolist() == [201.0, 202.0, 203.0]
    assert [bool(x) for x in o_df["all_verified_ok"].tolist()] == [True, False, True]

    # SomeValuesFrom on ActiveProjects
    some_values_sql = """
    WITH DEFINE RELATION CertifiedRel(id INT) AS (SELECT id FROM CertifiedLeads)
    SELECT
        pr.id AS pid,
        THERE EXISTS (ProjectStaff ps ON ps.proj_id = pr.id : CertifiedRel(ps.emp_id)) AS some_lead_ok
    FROM ActiveProjects pr
    """
    ul.parse_sql(some_values_sql)
    cur.execute(some_values_sql)
    _assert_sec2_clean(cur.get_sql_code())
    pr_df = cur.to_pandas()
    assert pr_df["pid"].tolist() == [301.0, 302.0, 303.0]
    assert [bool(x) for x in pr_df["some_lead_ok"].tolist()] == [True, False, False]

    # Aggregate 1.0000 sound & complete inconsistency detection F1 against DL oracle
    got_inconsistent = (
        [not bool(x) for x in p_df["disj_ok"].tolist()]
        + [not bool(x) for x in p_df["func_doc_ok"].tolist()]
        + [not bool(x) for x in p_df["min1_doc_ok"].tolist()]
        + [not bool(x) for x in p_df["xsd_ok"].tolist()]
        + [not bool(x) for x in o_df["all_verified_ok"].tolist()]
        + [not bool(x) for x in pr_df["some_lead_ok"].tolist()]
    )
    oracle_inconsistent = [
        False, True, False, False,   # disj
        False, True, False, False,   # func_doc
        False, False, False, True,   # min1_doc
        False, False, False, True,   # xsd
        False, True, False,          # AllValuesFrom
        False, True, True,           # SomeValuesFrom
    ]
    assert precision_score(oracle_inconsistent, got_inconsistent) == 1.0
    assert recall_score(oracle_inconsistent, got_inconsistent) == 1.0
    assert f1_score(oracle_inconsistent, got_inconsistent) == 1.0


# ---------------------------------------------------------------------------
# #186 — Neuro-Symbolic Differentiable OWL 2 KG Embeddings / LTN vs PyTorch Reference
# ---------------------------------------------------------------------------
def _make_owl2_kg_split(seed: int = 7):
    """Build deterministic 24-train / 12-test OWL 2 Family Knowledge Graph with partial ABox masks & HasChild."""
    rng = np.random.default_rng(seed)

    def _build_partition(n_per_role: int, id_offset: int):
        # Roles: 0..n-1 Mothers, n..2n-1 Fathers, 2n..3n-1 Children
        n = 3 * n_per_role
        y_mother = np.array([1] * n_per_role + [0] * (2 * n_per_role), dtype=np.float32)
        y_father = np.array([0] * n_per_role + [1] * n_per_role + [0] * n_per_role, dtype=np.float32)
        y_parent = np.maximum(y_mother, y_father)

        c1 = np.where(y_mother > 0.5, 1.0, -1.0) + rng.normal(0.0, 0.15, size=n)
        c2 = np.where(y_father > 0.5, 1.0, -1.0) + rng.normal(0.0, 0.15, size=n)
        c3 = np.where(y_parent > 0.5, 1.0, -1.0) + rng.normal(0.0, 0.12, size=n)

        # Partial observed ABox supervision (only half observed; rest learned via TBox + HasChild axioms)
        obs_mask_m = np.array([(1.0 if (i % 2 == 0) else 0.0) for i in range(n)], dtype=np.float32)
        obs_mask_f = np.array([(1.0 if (i % 2 == 0) else 0.0) for i in range(n)], dtype=np.float32)

        ids = np.arange(id_offset, id_offset + n, dtype=np.float32)
        abox_df = pd.DataFrame({
            "id": ids,
            "c1": c1.astype(np.float32),
            "c2": c2.astype(np.float32),
            "c3": c3.astype(np.float32),
            "obs_m": (y_mother * obs_mask_m).astype(np.float32),
            "obs_f": (y_father * obs_mask_f).astype(np.float32),
            "mask_m": obs_mask_m,
            "mask_f": obs_mask_f,
        })
        parent_ids = ids[y_parent > 0.5]
        child_ids = ids[y_parent < 0.5]
        edge_rows = []
        for idx, pid in enumerate(parent_ids):
            edge_rows.append({"parent_id": float(pid), "child_id": float(child_ids[idx % len(child_ids)]), "valid": 1.0})
        has_child_df = pd.DataFrame(edge_rows)
        return abox_df, has_child_df, y_mother, y_father, y_parent

    tr_abox, tr_hc, tr_m, tr_f, tr_p = _build_partition(8, 0)
    te_abox, te_hc, te_m, te_f, te_p = _build_partition(4, 100)
    return (tr_abox, tr_hc, tr_m, tr_f, tr_p), (te_abox, te_hc, te_m, te_f, te_p)


class _PyTorchOWL2LTNRef(nn.Module):
    """Architecture-equivalent PyTorch LTN baseline implementing the exact same OWL 2 Product+pMean axioms."""

    def __init__(self):
        super().__init__()
        self.wm1 = nn.Parameter(torch.zeros(1))
        self.wm2 = nn.Parameter(torch.zeros(1))
        self.wm3 = nn.Parameter(torch.zeros(1))
        self.bm = nn.Parameter(torch.zeros(1))

        self.wf1 = nn.Parameter(torch.zeros(1))
        self.wf2 = nn.Parameter(torch.zeros(1))
        self.wf3 = nn.Parameter(torch.zeros(1))
        self.bf = nn.Parameter(torch.zeros(1))

        self.wp1 = nn.Parameter(torch.zeros(1))
        self.wp2 = nn.Parameter(torch.zeros(1))
        self.wp3 = nn.Parameter(torch.zeros(1))
        self.bp = nn.Parameter(torch.zeros(1))

    def predict(self, c1: torch.Tensor, c2: torch.Tensor, c3: torch.Tensor):
        pm = torch.sigmoid(c1 * self.wm1 + c2 * self.wm2 + c3 * self.wm3 + self.bm)
        pf = torch.sigmoid(c1 * self.wf1 + c2 * self.wf2 + c3 * self.wf3 + self.bf)
        pp = torch.sigmoid(c1 * self.wp1 + c2 * self.wp2 + c3 * self.wp3 + self.bp)
        return pm, pf, pp


@doc_example(
    id="fol.flagship.owl2_neurosymbolic_kg",
    layer="layer2_fol",
    section="reference/owl2",
    title="Flagship OWL 2: Neuro-Symbolic Knowledge Graph LTN Training",
    order=40,
    grammar_rules=["for_all_expr", "implies_expr", "cast_bool_declaration"],
    symbols=["connect"],
    summary="Jointly train neural predicates under OWL 2 TBox axioms with explicit alpha-cut evaluation.",
)
def test_owl2_186_neurosymbolic_kg_embeddings_vs_pytorch_ltn():
    """#186: Native UrsinaSQL LTN OWL 2 KG training reaches >=0.95 ROC-AUC & parity with PyTorch LTN baseline."""
    (tr_abox, tr_hc, _, _, _), (te_abox, te_hc, te_m, te_f, te_p) = _make_owl2_kg_split(seed=7)

    # 1. UrsinaSQL native differentiable FOL-LTN query
    sql_train = """
    CONFIG {
        model_mode = 'train',
        loss_id = ['sup_loss', 'tbox_loss'],
        logic_mode = 'product',
        quantifier_mode = 'pmean',
        quantifier_p = 2.0,
        optimizer = 'adam',
        lr = 0.2,
        epochs = 180,
        compile_model = False,
        auto_scale = False
    }
    WITH PARAMETERS p AS (
        Optimized Tensor(1, init='zeros') wm1,
        Optimized Tensor(1, init='zeros') wm2,
        Optimized Tensor(1, init='zeros') wm3,
        Optimized Tensor(1, init='zeros') bm,
        Optimized Tensor(1, init='zeros') wf1,
        Optimized Tensor(1, init='zeros') wf2,
        Optimized Tensor(1, init='zeros') wf3,
        Optimized Tensor(1, init='zeros') bf,
        Optimized Tensor(1, init='zeros') wp1,
        Optimized Tensor(1, init='zeros') wp2,
        Optimized Tensor(1, init='zeros') wp3,
        Optimized Tensor(1, init='zeros') bp
    ),
    DEFINE PREDICATE IsMother(x1 FLOAT, x2 FLOAT, x3 FLOAT) AS (sigmoid(x1 * p.wm1 + x2 * p.wm2 + x3 * p.wm3 + p.bm)),
    DEFINE PREDICATE IsFather(x1 FLOAT, x2 FLOAT, x3 FLOAT) AS (sigmoid(x1 * p.wf1 + x2 * p.wf2 + x3 * p.wf3 + p.bf)),
    DEFINE PREDICATE IsParent(x1 FLOAT, x2 FLOAT, x3 FLOAT) AS (sigmoid(x1 * p.wp1 + x2 * p.wp2 + x3 * p.wp3 + p.bp)),
    sup_loss AS (
        SELECT
            mean(
                a.mask_m * (CAST(IsMother(a.c1, a.c2, a.c3) AS FLOAT) - a.obs_m) * (CAST(IsMother(a.c1, a.c2, a.c3) AS FLOAT) - a.obs_m)
                + a.mask_f * (CAST(IsFather(a.c1, a.c2, a.c3) AS FLOAT) - a.obs_f) * (CAST(IsFather(a.c1, a.c2, a.c3) AS FLOAT) - a.obs_f)
            ) AS sup_loss
        FROM abox a
    ),
    tbox_axioms AS (
        SELECT
            FOR ALL (IsMother(a.c1, a.c2, a.c3) IMPLIES IsParent(a.c1, a.c2, a.c3) USING abox a CROSS_OK) AS ax_m_sub_p,
            FOR ALL (IsFather(a.c1, a.c2, a.c3) IMPLIES IsParent(a.c1, a.c2, a.c3) USING abox a CROSS_OK) AS ax_f_sub_p,
            FOR ALL (NOT (IsMother(a.c1, a.c2, a.c3) AND IsFather(a.c1, a.c2, a.c3)) USING abox a CROSS_OK) AS ax_disj,
            FOR ALL ((THERE EXISTS (hc.valid > 0.5 USING HasChild hc ON hc.parent_id = a.id) IMPLIES IsParent(a.c1, a.c2, a.c3)) USING abox a CROSS_OK) AS ax_has_child_pos,
            FOR ALL (((NOT THERE EXISTS (hc.valid > 0.5 USING HasChild hc ON hc.parent_id = a.id)) IMPLIES NOT IsParent(a.c1, a.c2, a.c3)) USING abox a CROSS_OK) AS ax_no_child_neg
        FROM abox a
    ),
    tbox_loss AS (
        SELECT
            mean(
                (1.0 - CAST(tbox_axioms.ax_m_sub_p AS FLOAT)) * (1.0 - CAST(tbox_axioms.ax_m_sub_p AS FLOAT))
                + (1.0 - CAST(tbox_axioms.ax_f_sub_p AS FLOAT)) * (1.0 - CAST(tbox_axioms.ax_f_sub_p AS FLOAT))
                + (1.0 - CAST(tbox_axioms.ax_disj AS FLOAT)) * (1.0 - CAST(tbox_axioms.ax_disj AS FLOAT))
                + (1.0 - CAST(tbox_axioms.ax_has_child_pos AS FLOAT)) * (1.0 - CAST(tbox_axioms.ax_has_child_pos AS FLOAT))
                + (1.0 - CAST(tbox_axioms.ax_no_child_neg AS FLOAT)) * (1.0 - CAST(tbox_axioms.ax_no_child_neg AS FLOAT))
            ) AS tbox_loss
        FROM tbox_axioms
    )
    SELECT a.id AS id, IsParent(a.c1, a.c2, a.c3) AS p_parent FROM abox a
    """
    ul.parse_sql(sql_train)
    torch.manual_seed(7)
    conn = db.connect(":memory:")
    conn.register("abox", tr_abox)
    conn.register("HasChild", tr_hc)
    cur = conn.cursor()
    cur.execute(sql_train)
    _assert_sec2_clean(cur.get_sql_code())

    model = cur.get_dataframe()
    assert model.loss_history[-1] < model.loss_history[0] * 0.05

    # Extract learned parameters safely by name suffix
    params_map = dict(model.named_parameters())

    def _p(suffix: str) -> float:
        t = params_map.get(f"p.{suffix}")
        if t is None:
            t = next(v for k, v in params_map.items() if k.endswith(suffix))
        return float(t.detach().reshape(-1)[0].item())

    # Evaluate learned predicates + OWL 2 soft TBox axioms on unseen held-out test set via UrsinaSQL
    # --8<-- [start:sql]
    sql_eval = f"""
    CONFIG {{ logic_mode = 'product', quantifier_mode = 'pmean', quantifier_p = 2.0 }}
    WITH
        DEFINE PREDICATE TestMother(x1 FLOAT, x2 FLOAT, x3 FLOAT) AS (sigmoid(x1 * ({_p('wm1'):.6f}) + x2 * ({_p('wm2'):.6f}) + x3 * ({_p('wm3'):.6f}) + ({_p('bm'):.6f}))),
        DEFINE PREDICATE TestFather(x1 FLOAT, x2 FLOAT, x3 FLOAT) AS (sigmoid(x1 * ({_p('wf1'):.6f}) + x2 * ({_p('wf2'):.6f}) + x3 * ({_p('wf3'):.6f}) + ({_p('bf'):.6f}))),
        DEFINE PREDICATE TestParent(x1 FLOAT, x2 FLOAT, x3 FLOAT) AS (sigmoid(x1 * ({_p('wp1'):.6f}) + x2 * ({_p('wp2'):.6f}) + x3 * ({_p('wp3'):.6f}) + ({_p('bp'):.6f})))
    SELECT
        a.id AS id,
        TestMother(a.c1, a.c2, a.c3)::FUZZY AS prob_m,
        TestFather(a.c1, a.c2, a.c3)::FUZZY AS prob_f,
        TestParent(a.c1, a.c2, a.c3)::FUZZY AS prob_p,
        TestParent(a.c1, a.c2, a.c3)::BOOL AT 0.5 AS pred_p,
        NOT (TestMother(a.c1, a.c2, a.c3)::BOOL AT 0.5 AND TestFather(a.c1, a.c2, a.c3)::BOOL AT 0.5) AS disj_crisp_ok,
        FOR ALL (TestMother(a.c1, a.c2, a.c3) IMPLIES TestParent(a.c1, a.c2, a.c3) USING abox a CROSS_OK) AS test_ax_m,
        FOR ALL (TestFather(a.c1, a.c2, a.c3) IMPLIES TestParent(a.c1, a.c2, a.c3) USING abox a CROSS_OK) AS test_ax_f,
        FOR ALL (NOT (TestMother(a.c1, a.c2, a.c3) AND TestFather(a.c1, a.c2, a.c3)) USING abox a CROSS_OK) AS test_ax_disj
    FROM abox a
    """
    # --8<-- [end:sql]
    conn_ev = db.connect(":memory:")
    conn_ev.register("abox", te_abox)
    cur_ev = conn_ev.cursor()
    cur_ev.execute(sql_eval)
    ev_df = cur_ev.to_pandas()

    ursina_parent_scores = ev_df["prob_p"].to_numpy(dtype=np.float32)
    ursina_auc = float(roc_auc_score(te_p, ursina_parent_scores))
    ursina_acc = float(accuracy_score(te_p, [int(bool(v)) for v in ev_df["pred_p"].tolist()]))

    assert ursina_auc >= 0.95
    assert ursina_acc >= 0.95
    assert all(bool(x) for x in ev_df["disj_crisp_ok"].tolist())
    assert float(ev_df["test_ax_m"].iloc[0]) > 0.90
    assert float(ev_df["test_ax_f"].iloc[0]) > 0.90
    assert float(ev_df["test_ax_disj"].iloc[0]) > 0.90

    # 2. Architecture-equivalent PyTorch LTN reference baseline
    torch.manual_seed(7)
    ref = _PyTorchOWL2LTNRef()
    opt = torch.optim.Adam(ref.parameters(), lr=0.2)

    tr_c1 = torch.tensor(tr_abox["c1"].values)
    tr_c2 = torch.tensor(tr_abox["c2"].values)
    tr_c3 = torch.tensor(tr_abox["c3"].values)
    tr_om = torch.tensor(tr_abox["obs_m"].values)
    tr_of = torch.tensor(tr_abox["obs_f"].values)
    tr_mm = torch.tensor(tr_abox["mask_m"].values)
    tr_mf = torch.tensor(tr_abox["mask_f"].values)
    tr_has_child = torch.tensor([1.0 if uid in set(tr_hc["parent_id"].tolist()) else 0.0 for uid in tr_abox["id"].tolist()])
    oid = torch.zeros((len(tr_abox),), dtype=torch.long)

    for _ in range(180):
        opt.zero_grad()
        pm, pf, pp = ref.predict(tr_c1, tr_c2, tr_c3)
        sup_loss = torch.mean(tr_mm * (pm - tr_om) ** 2 + tr_mf * (pf - tr_of) ** 2)
        ax_m = fol_quant_agg_tensor(1, oid, fol_implies(pm, pp, "product"), "ALL", True, "pmean", 2.0)
        ax_f = fol_quant_agg_tensor(1, oid, fol_implies(pf, pp, "product"), "ALL", True, "pmean", 2.0)
        ax_d = fol_quant_agg_tensor(1, oid, fol_not(fol_and(pm, pf, "product"), "product"), "ALL", True, "pmean", 2.0)
        ax_hc = fol_quant_agg_tensor(1, oid, fol_implies(tr_has_child, pp, "product"), "ALL", True, "pmean", 2.0)
        ax_nc = fol_quant_agg_tensor(1, oid, fol_implies(1.0 - tr_has_child, fol_not(pp, "product"), "product"), "ALL", True, "pmean", 2.0)
        loss = sup_loss + (1.0 - ax_m) ** 2 + (1.0 - ax_f) ** 2 + (1.0 - ax_d) ** 2 + (1.0 - ax_hc) ** 2 + (1.0 - ax_nc) ** 2
        loss.backward()
        opt.step()

    with torch.no_grad():
        _, _, ref_pp = ref.predict(
            torch.tensor(te_abox["c1"].values),
            torch.tensor(te_abox["c2"].values),
            torch.tensor(te_abox["c3"].values),
        )
        ref_auc = float(roc_auc_score(te_p, ref_pp.numpy()))

    assert ref_auc >= 0.95
    assert ursina_auc >= ref_auc - 0.02


# ---------------------------------------------------------------------------
# Cyclic Recursive Relation Deduplication & Lossless Phase 5 Grammar Roundtrip
# ---------------------------------------------------------------------------
def test_phase5_cyclic_recursive_relation_dedup_prevents_blowup():
    """Cyclic complete graph with MAX_DEPTH 8 deduplicates every step to exact 16 tuples without 2^K explosion."""
    edges_df = pd.DataFrame({
        "src": [0.0, 1.0, 2.0, 3.0],
        "dst": [1.0, 2.0, 3.0, 0.0],
    })
    sql = """
    WITH DEFINE RELATION CycleReach(src INT, dst INT) AS (
        SELECT src, dst FROM CycleEdges
        UNION
        SELECT c.src AS src, e.dst AS dst FROM CycleReach c JOIN CycleEdges e ON c.dst = e.src
    ) MAX_DEPTH 8
    SELECT src, dst FROM CycleReach
    """
    ul.parse_sql(sql)
    conn = db.connect(":memory:")
    conn.register("CycleEdges", edges_df)
    cur = conn.cursor()
    cur.execute(sql)
    _assert_sec2_clean(cur.get_sql_code())
    pdf = cur.to_pandas()
    got = {(int(round(r.src)), int(round(r.dst))) for _, r in pdf.iterrows()}
    expected = {(u, v) for u in range(4) for v in range(4)}
    assert got == expected
    assert len(pdf) == 16


def test_phase5_end_to_end_owl2_lossless_roundtrip():
    """SHA256 grammar parity + lossless SQL -> Lark -> SQLGlot -> SQL -> Lark roundtrip for OWL 2 queries."""
    root = Path(__file__).resolve().parents[2]
    g_root = (root / "ursinasql.lark").read_bytes()
    g_pkg = (root / "ursina_sql" / "ursinasql.lark").read_bytes()
    assert hashlib.sha256(g_root).hexdigest() == hashlib.sha256(g_pkg).hexdigest()

    owl2_queries = [
        """WITH DEFINE RELATION SubClassOf(sub_cls INT, sup_cls INT) AS (SELECT sub_cls, sup_cls FROM SubClassAxioms UNION SELECT sc.sub_cls, ax.sup_cls FROM SubClassOf sc JOIN SubClassAxioms ax ON sc.sup_cls = ax.sub_cls) MAX_DEPTH 6 SELECT sub_cls, sup_cls FROM SubClassOf""",
        """WITH DEFINE RELATION VerifiedRel(id INT) AS (SELECT id FROM VerifiedItems) SELECT o.id AS oid, FOR ALL (OrderItems oi ON oi.order_id = o.id : VerifiedRel(oi.item_id)) AS all_verified_ok FROM ApprovedOrders o""",
        """SELECT p.id AS eid, NOT (PhysicianRel(p.id) AND PatientRel(p.id)) AS disj_ok, FOR ALL (PrimaryDoc d1 ON d1.pid = p.id : FOR ALL (PrimaryDoc d2 ON d2.pid = p.id : d1.doc_id = d2.doc_id)) AS func_doc_ok FROM Persons p""",
    ]
    for q in owl2_queries:
        ul.parse_sql(q)
        ast = sqlglot.parse_one(q, dialect=UrsinaSQL)
        regen = ast.sql(dialect=UrsinaSQL)
        ul.parse_sql(regen)
