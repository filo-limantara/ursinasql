"""
Verification tests for:
    - Phase 2.1: Global ID Synchronization (DictionaryBuilder, GlobalDictionaryRegistry)
    - Phase 3:   Neural Sharding (CentroidRouter, ManifestV2, SemanticIndexDef)

Test Strategy:
    1. DictionaryBuilder: deterministic fit, encode/decode, append-safety, freeze.
    2. GlobalDictionaryRegistry: multi-column coordination, manifest round-trip.
    3. CentroidRouter: Top-1 routing, provability, serialization.
    4. ManifestV2: full schema round-trip, V1 compatibility, validation.
    5. SemanticIndexDef: singular, compound (template/concat/weighted_avg).
    6. Integration: multi-shard write with global dict → read back consistently.
"""

import pytest
import os
import sys
import json
import math

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ursinas_core import (
    DictionaryBuilder,
    GlobalDictionaryRegistry,
    CentroidRouter,
    CentroidInfo,
    ManifestV2,
    SemanticIndexDef,
)


# ═════════════════════════════════════════════════════════════════════════
# Phase 2.1: Global ID Synchronization
# ═════════════════════════════════════════════════════════════════════════

class TestDictionaryBuilder:
    """Unit tests for DictionaryBuilder."""

    def test_fit_deterministic_order(self):
        """IDs must be assigned in sorted order regardless of input order."""
        b1 = DictionaryBuilder().fit(["Banana", "Apple", "Cherry"])
        b2 = DictionaryBuilder().fit(["Cherry", "Apple", "Banana"])
        assert b1.encode(["Apple"]) == b2.encode(["Apple"])
        assert b1.encode(["Banana"]) == b2.encode(["Banana"])
        assert b1.encode(["Cherry"]) == b2.encode(["Cherry"])
        # Sorted order: Apple=0, Banana=1, Cherry=2
        assert b1.encode(["Apple", "Banana", "Cherry"]) == [0, 1, 2]

    def test_fit_deduplication(self):
        """Duplicate values should not create duplicate IDs."""
        b = DictionaryBuilder().fit(["A", "B", "A", "B", "A"])
        assert b.size == 2

    def test_encode_decode_roundtrip(self):
        b = DictionaryBuilder().fit(["X", "Y", "Z"])
        encoded = b.encode(["Z", "X", "Y", "X"])
        decoded = b.decode(encoded)
        assert decoded == ["Z", "X", "Y", "X"]

    def test_encode_unknown_raises(self):
        b = DictionaryBuilder().fit(["A", "B"])
        with pytest.raises(KeyError, match="not in dictionary"):
            b.encode(["C"])

    def test_decode_unknown_raises(self):
        b = DictionaryBuilder().fit(["A"])
        with pytest.raises(KeyError, match="not in dictionary"):
            b.decode([999])

    def test_extend_append_safe(self):
        """extend() must assign new IDs without invalidating existing ones."""
        b = DictionaryBuilder().fit(["A", "B"])
        old_a = b.encode(["A"])[0]
        old_b = b.encode(["B"])[0]
        new_vals = b.extend(["C", "A"])  # "A" already exists
        assert new_vals == ["C"]
        assert b.encode(["A"])[0] == old_a  # Unchanged
        assert b.encode(["B"])[0] == old_b  # Unchanged
        assert b.size == 3

    def test_freeze_blocks_fit(self):
        b = DictionaryBuilder().fit(["A"]).freeze()
        with pytest.raises(RuntimeError, match="frozen"):
            b.fit(["B"])

    def test_freeze_allows_extend(self):
        b = DictionaryBuilder().fit(["A"]).freeze()
        b.extend(["B"])  # Should not raise
        assert b.size == 2

    def test_serialization_roundtrip(self):
        b = DictionaryBuilder().fit(["Tokyo", "Jakarta", "Berlin"])
        d = b.to_dict()
        b2 = DictionaryBuilder.from_dict(d)
        assert b2.encode(["Jakarta"]) == b.encode(["Jakarta"])
        assert b2.is_frozen  # from_dict always returns frozen

    def test_contains(self):
        b = DictionaryBuilder().fit(["A", "B"])
        assert "A" in b
        assert "C" not in b


class TestGlobalDictionaryRegistry:
    """Unit tests for GlobalDictionaryRegistry."""

    def test_fit_multiple_columns(self):
        reg = GlobalDictionaryRegistry()
        reg.fit_column("city", ["Jakarta", "Tokyo", "Berlin"])
        reg.fit_column("color", ["Red", "Blue"])
        assert len(reg.dict_ids) == 2
        assert "city" in reg
        assert "color" in reg

    def test_encode_across_shards(self):
        """The core Global ID Sync test: same values from different shards
        must get the same integer IDs."""
        reg = GlobalDictionaryRegistry()
        # Shard 0 has cities: Jakarta, Tokyo
        reg.fit_column("city", ["Jakarta", "Tokyo"])
        # Shard 1 has cities: Tokyo, Berlin
        reg.fit_column("city", ["Tokyo", "Berlin"])

        # All three cities should be in the global dict
        builder = reg.get_builder("city")
        assert builder.size == 3

        # The critical test: encode from both shards
        shard0_ids = reg.encode_column("city", ["Jakarta", "Tokyo"])
        shard1_ids = reg.encode_column("city", ["Tokyo", "Berlin"])
        # Tokyo must have the same ID in both shards
        assert shard0_ids[1] == shard1_ids[0]

    def test_manifest_roundtrip(self):
        reg = GlobalDictionaryRegistry()
        reg.fit_column("city", ["A", "B", "C"])
        reg.fit_column("color", ["Red", "Blue"])
        
        manifest_data = reg.to_manifest()
        reg2 = GlobalDictionaryRegistry.from_manifest(manifest_data)
        
        assert reg2.encode_column("city", ["B"]) == reg.encode_column("city", ["B"])
        assert reg2.encode_column("color", ["Red"]) == reg.encode_column("color", ["Red"])

    def test_unknown_dict_id_raises(self):
        reg = GlobalDictionaryRegistry()
        with pytest.raises(KeyError, match="No dictionary"):
            reg.encode_column("nonexistent", ["X"])


# ═════════════════════════════════════════════════════════════════════════
# Phase 3.1: CentroidRouter
# ═════════════════════════════════════════════════════════════════════════

class TestCentroidRouter:
    """Unit tests for CentroidRouter."""

    def _make_router(self):
        """Create a router with 3 well-separated centroids."""
        router = CentroidRouter(namespace="test_ns")
        router.add_centroid(CentroidInfo(shard_id=0, vector=[0.0, 0.0], radius=1.0, row_count=100))
        router.add_centroid(CentroidInfo(shard_id=1, vector=[10.0, 0.0], radius=1.0, row_count=200))
        router.add_centroid(CentroidInfo(shard_id=2, vector=[0.0, 10.0], radius=1.0, row_count=150))
        return router

    def test_route_nearest(self):
        router = self._make_router()
        assert router.route([0.5, 0.5]) == 0
        assert router.route([9.5, 0.0]) == 1
        assert router.route([0.0, 9.5]) == 2

    def test_route_empty_raises(self):
        router = CentroidRouter()
        with pytest.raises(ValueError, match="No centroids"):
            router.route([1.0, 2.0])

    def test_route_dimension_mismatch(self):
        router = self._make_router()
        with pytest.raises(ValueError, match="Dimension mismatch"):
            router.route([1.0])

    def test_provable_well_separated(self):
        """Well-separated centroids should be provable."""
        router = self._make_router()
        is_prov, shard_id = router.is_provable([0.5, 0.5])
        assert shard_id == 0
        assert is_prov  # centroids are 10 units apart, radius 1

    def test_provable_overlapping(self):
        """Overlapping centroids should NOT be provable."""
        router = CentroidRouter()
        router.add_centroid(CentroidInfo(shard_id=0, vector=[0.0], radius=5.0))
        router.add_centroid(CentroidInfo(shard_id=1, vector=[3.0], radius=5.0))
        is_prov, _ = router.is_provable([1.0])
        assert not is_prov  # radii overlap

    def test_serialization_roundtrip(self):
        router = self._make_router()
        entry = router.to_manifest_entry()
        router2 = CentroidRouter.from_manifest_entry(entry)
        assert router2.n_shards == 3
        assert router2.namespace == "test_ns"
        assert router2.route([0.5, 0.5]) == router.route([0.5, 0.5])

    def test_route_with_distance(self):
        router = self._make_router()
        shard_id, dist = router.route_with_distance([0.0, 0.0])
        assert shard_id == 0
        assert dist == 0.0  # Exact centroid match


# ═════════════════════════════════════════════════════════════════════════
# Phase 3.2: ManifestV2
# ═════════════════════════════════════════════════════════════════════════

class TestManifestV2:
    """Unit tests for ManifestV2."""

    def test_full_roundtrip(self):
        m = ManifestV2()
        m.set_table_meta(row_count=1000, partition_count=2)
        m.add_column("id", "int64")
        m.add_column("city", "categorical", dictionary_id="city_dict")
        m.add_partition(0, row_count=500, row_group_idx=0)
        m.add_partition(1, row_count=500, row_group_idx=1)
        m.set_dictionaries({"city_dict": {"0": "Jakarta", "1": "Tokyo"}})

        # Add routing
        router = CentroidRouter(namespace="city_idx")
        router.add_centroid(CentroidInfo(shard_id=0, vector=[1.0, 2.0], radius=0.5))
        router.add_centroid(CentroidInfo(shard_id=1, vector=[3.0, 4.0], radius=0.6))
        m.add_routing(router)

        # Add index
        m.add_index(SemanticIndexDef(
            name="city_idx", columns=["city"],
            index_type="singular", fusion="none"
        ))

        # Serialize and reload
        json_str = m.to_json()
        data = json.loads(json_str)
        m2 = ManifestV2.load_from_dict(data)

        assert m2.row_count == 1000
        assert m2.partition_count == 2
        assert len(m2.columns) == 2
        assert len(m2.partitions) == 2
        assert m2.dictionaries["city_dict"]["0"] == "Jakarta"
        
        routers = m2.get_routers()
        assert len(routers) == 1
        assert routers[0].namespace == "city_idx"

        indexes = m2.get_indexes()
        assert len(indexes) == 1
        assert indexes[0].name == "city_idx"

    def test_v1_compatibility(self):
        """V1 flat manifests should be upgradeable to V2."""
        v1_data = {
            "row_count": 100,
            "partition_count": 1,
            "columns": [{"name": "val", "dtype": "float32"}],
            "dictionaries": {},
            "extra": {
                "partitions": [{"id": 0, "row_count": 100}]
            }
        }
        m = ManifestV2.load_from_dict(v1_data)
        assert m.row_count == 100
        assert len(m.partitions) == 1

    def test_validation_partition_mismatch(self):
        m = ManifestV2()
        m.set_table_meta(partition_count=5)
        m.add_partition(0, row_count=100)
        errors = m.validate()
        assert any("Partition count mismatch" in e for e in errors)

    def test_get_router_by_namespace(self):
        m = ManifestV2()
        r1 = CentroidRouter(namespace="ns_a")
        r1.add_centroid(CentroidInfo(shard_id=0, vector=[1.0]))
        r2 = CentroidRouter(namespace="ns_b")
        r2.add_centroid(CentroidInfo(shard_id=0, vector=[2.0]))
        m.add_routing(r1)
        m.add_routing(r2)
        
        found = m.get_router("ns_b")
        assert found is not None
        assert found.namespace == "ns_b"
        assert m.get_router("ns_c") is None


# ═════════════════════════════════════════════════════════════════════════
# Phase 3.3: SemanticIndexDef
# ═════════════════════════════════════════════════════════════════════════

class TestSemanticIndexDef:
    """Unit tests for SemanticIndexDef."""

    def test_singular_valid(self):
        idx = SemanticIndexDef(name="city_idx", columns=["city"], index_type="singular")
        assert idx.validate() == []

    def test_singular_multi_column_invalid(self):
        idx = SemanticIndexDef(name="bad", columns=["a", "b"], index_type="singular")
        errors = idx.validate()
        assert any("exactly 1 column" in e for e in errors)

    def test_compound_template_valid(self):
        idx = SemanticIndexDef(
            name="loc_weather",
            columns=["city", "weather"],
            index_type="compound",
            fusion="template",
            template="{city} in {weather} season",
        )
        assert idx.validate() == []

    def test_compound_template_missing(self):
        idx = SemanticIndexDef(
            name="bad", columns=["a", "b"],
            index_type="compound", fusion="template"
        )
        errors = idx.validate()
        assert any("requires a template" in e for e in errors)

    def test_compound_weighted_avg_valid(self):
        idx = SemanticIndexDef(
            name="multi",
            columns=["title", "desc"],
            index_type="compound",
            fusion="weighted_avg",
            weights={"title": 0.7, "desc": 0.3},
        )
        assert idx.validate() == []

    def test_compound_weighted_avg_missing_weight(self):
        idx = SemanticIndexDef(
            name="bad",
            columns=["title", "desc"],
            index_type="compound",
            fusion="weighted_avg",
            weights={"title": 0.7},  # Missing "desc"
        )
        errors = idx.validate()
        assert any("missing weights" in e for e in errors)

    def test_serialization_roundtrip(self):
        idx = SemanticIndexDef(
            name="test", columns=["a", "b"],
            index_type="compound", fusion="concat",
            embedding_dim=2048,
        )
        d = idx.to_dict()
        idx2 = SemanticIndexDef.from_dict(d)
        assert idx2.name == "test"
        assert idx2.fusion == "concat"
        assert idx2.embedding_dim == 2048

    def test_empty_name_invalid(self):
        idx = SemanticIndexDef(name="", columns=["a"])
        errors = idx.validate()
        assert any("name is required" in e for e in errors)

    def test_no_columns_invalid(self):
        idx = SemanticIndexDef(name="test", columns=[])
        errors = idx.validate()
        assert any("no columns" in e for e in errors)


# ═════════════════════════════════════════════════════════════════════════
# Integration: Multi-Shard Global Dict Consistency
# ═════════════════════════════════════════════════════════════════════════

class TestGlobalDictIntegration:
    """End-to-end test simulating multi-shard write with global dictionary."""

    def test_multi_shard_consistency(self):
        """Simulate writing 3 shards with overlapping categorical values.
        The global dictionary must assign identical IDs across all shards."""
        # Step 1: Build global dictionary from all shards
        registry = GlobalDictionaryRegistry()

        shard_0_cities = ["Jakarta", "Tokyo"]
        shard_1_cities = ["Tokyo", "Berlin", "Jakarta"]
        shard_2_cities = ["Berlin", "Paris"]

        registry.fit_column("city", shard_0_cities)
        registry.fit_column("city", shard_1_cities)
        registry.fit_column("city", shard_2_cities)

        # Step 2: Encode each shard using the SAME global dictionary
        enc_0 = registry.encode_column("city", shard_0_cities)
        enc_1 = registry.encode_column("city", shard_1_cities)
        enc_2 = registry.encode_column("city", shard_2_cities)

        # Step 3: Verify consistency
        # "Jakarta" must have the same ID everywhere
        jakarta_in_0 = enc_0[0]
        jakarta_in_1 = enc_1[2]
        assert jakarta_in_0 == jakarta_in_1

        # "Tokyo" must have the same ID everywhere
        tokyo_in_0 = enc_0[1]
        tokyo_in_1 = enc_1[0]
        assert tokyo_in_0 == tokyo_in_1

        # "Berlin" must have the same ID everywhere
        berlin_in_1 = enc_1[1]
        berlin_in_2 = enc_2[0]
        assert berlin_in_1 == berlin_in_2

        # Step 4: Serialize to manifest and reload
        manifest_dicts = registry.to_manifest()
        registry_loaded = GlobalDictionaryRegistry.from_manifest(manifest_dicts)

        # Re-encode after loading — must be identical
        enc_0_reloaded = registry_loaded.encode_column("city", shard_0_cities)
        assert enc_0_reloaded == enc_0

    def test_append_new_shard_preserves_existing(self):
        """Adding a new shard with new values must NOT change existing IDs."""
        registry = GlobalDictionaryRegistry()
        registry.fit_column("city", ["A", "B", "C"])
        original_ids = registry.encode_column("city", ["A", "B", "C"])

        # Add new shard with new city
        registry.fit_column("city", ["D", "A"])
        new_ids = registry.encode_column("city", ["A", "B", "C"])

        # Original IDs must be unchanged
        assert new_ids == original_ids
        # "D" gets a new ID
        assert registry.encode_column("city", ["D"])[0] == 3


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
