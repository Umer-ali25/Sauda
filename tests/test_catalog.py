from sauda.catalog import get_catalog


def test_catalog_loads_with_consistent_prices():
    catalog = get_catalog()
    assert len(catalog.products) >= 60
    assert len({p.id for p in catalog.products}) == len(catalog.products)
    for p in catalog.products:
        assert p.floor_price < p.target_price < p.list_price


def test_get_is_case_insensitive():
    assert get_catalog().get("gro-001").id == "GRO-001"
    assert get_catalog().get("NOPE-999") is None


def test_search_by_name_and_plural():
    names = [p.name for p in get_catalog().search("eggs")]
    assert names and "Eggs" in names[0]


def test_search_tolerates_typos():
    names = [p.name for p in get_catalog().search("shampo")]
    assert any("Shampoo" in n for n in names)


def test_search_by_local_tag():
    assert any("Atta" in p.name for p in get_catalog().search("atta"))


def test_category_filter_and_max_price():
    results = get_catalog().search("", category="electronics", max_price=2000)
    assert results
    assert all(p.category == "Electronics" and p.list_price <= 2000 for p in results)


def test_search_without_match_returns_empty():
    assert get_catalog().search("spaceship") == []
