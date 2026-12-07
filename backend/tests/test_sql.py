"""Text-to-SQL: sandbox safety, rule-based semantic layer, chart selection, execution-accuracy benchmark."""
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.sql import agent, db

client = TestClient(app)


def test_schema_lists_tables_and_prompt():
    r = client.get("/api/sql/schema").json()
    assert [t["table"] for t in r["tables"]] == ["customers", "products", "orders", "order_items"]
    assert "REFERENCES orders(id)" in r["prompt"] or "REFERENCES orders.id" in r["prompt"]


@pytest.mark.parametrize("sql", [
    "DELETE FROM orders", "DROP TABLE customers", "UPDATE products SET price = 0",
    "SELECT 1; DELETE FROM orders", "ATTACH DATABASE '/tmp/x.db' AS x", "PRAGMA table_info(orders)",
    "INSERT INTO customers VALUES (999, 'x', 'y', 'z', '2025-01-01')",
])
def test_sandbox_rejects_writes_and_side_effects(sql):
    assert client.post("/api/sql/run", json={"sql": sql}).status_code == 400
    assert client.post("/api/sql/run", json={"sql": "SELECT COUNT(*) FROM orders"}).json()["rows"] == [[2000]]


def test_sandbox_stops_runaway_queries():
    r = client.post("/api/sql/run", json={"sql": "WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM n) SELECT COUNT(*) FROM n"})
    assert r.status_code == 400 and "3 s" in r.json()["detail"]


def test_rule_based_question_with_chart():
    r = client.post("/api/sql/ask", json={"question": "Top 5 products by revenue in 2025"}).json()
    assert r["attempts"][0]["method"] == "rules" and len(r["rows"]) == 5
    assert r["rows"][0][1] >= r["rows"][-1][1] and r["chart"]["type"] == "bar"
    monthly = client.post("/api/sql/ask", json={"question": "Total revenue by month"}).json()
    assert monthly["chart"]["type"] == "line" and monthly["rows"][0][0] == "2025-01"
    assert client.post("/api/sql/ask", json={"question": "Which customers never ordered?"}).status_code == 400


def test_chart_spec_shapes():
    assert agent.chart_spec(["n"], [[3]])["type"] == "kpi"
    assert agent.chart_spec(["seg", "v"], [["a", 1], ["b", 2]])["type"] == "bar"
    assert agent.chart_spec(["a", "b"], [["x", "y"]])["type"] == "table"
    assert agent.extract_sql("Here:\n```sql\nSELECT 1;\n```") == "SELECT 1;"


def test_benchmark_rules_handle_simple_questions_only():
    r = client.post("/api/sql/benchmark", json={}).json()
    by_q = {row["question"]: row for row in r["rows"]}
    assert by_q["Total revenue by category"]["correct"]
    assert not by_q["Which customers have never placed an order?"]["correct"]
    assert 0.4 <= r["accuracy"] < 1.0


def test_sandbox_bounds_memory():
    with pytest.raises(ValueError, match="too big"):
        db.run_sql("SELECT group_concat(randomblob(100000)) FROM orders")


def test_rules_reject_ratios_and_prefer_revenue_over_bare_orders():
    with pytest.raises(ValueError):
        agent.rule_based_sql("What share of orders were refunded each month in 2025?")
    assert "AS revenue" in agent.rule_based_sql("Total revenue from orders in 2025")


def test_same_result_handles_nulls():
    assert agent.same_result({"rows": [["a"], [None]]}, {"rows": [[None], ["a"]]})
    assert not agent.same_result({"rows": [["a"], [None]]}, {"rows": [["a"], ["b"]]})


def test_customer_ranking_groups_by_id():
    sql = agent.rule_based_sql("Top 5 customers by revenue")
    assert "GROUP BY c.id" in sql and len(db.run_sql(sql)["rows"]) == 5


def test_customer_counts_include_non_purchasers():
    total = db.run_sql(agent.rule_based_sql("How many customers do we have?"))["rows"][0][0]
    assert total == 150
    de = db.run_sql(agent.rule_based_sql("How many customers in Germany?"))["rows"][0][0]
    assert de == db.run_sql("SELECT COUNT(*) FROM customers WHERE country = 'Germany'")["rows"][0][0]
    assert "o.status" in agent.rule_based_sql("How many customers bought in 2025?")


def test_rule_based_phrasing_edge_cases():
    from app.sql.agent import rule_based_sql
    assert "p.category = 'Laptops'" in rule_based_sql("How many customers ordered Laptops?")
    assert "COUNT(DISTINCT o.id) AS orders" in rule_based_sql("Total orders for phones sold in 2025")
    assert rule_based_sql("Bottom 2 countries by number of customers").endswith("ORDER BY 2 ASC LIMIT 2")
    assert "revenue" in rule_based_sql("Total revenue generated in 2025")
    by_status = rule_based_sql("Number of orders by status including refunded")
    assert "o.status AS status" in by_status and "WHERE" not in by_status


def test_rule_based_status_metric_boundaries_and_default_top():
    from app.sql.agent import rule_based_sql, same_result
    assert "AS revenue" in rule_based_sql("Total revenue by customer country")
    sql = rule_based_sql("How many orders have refunded status?")
    assert "o.status = 'refunded'" in sql and "GROUP BY" not in sql
    assert rule_based_sql("Top customers by revenue").endswith("LIMIT 10")
    assert same_result({"rows": [["a", 12.3]]}, {"rows": [["a", 12.34]]})
    assert not same_result({"rows": [["a", 10.01]]}, {"rows": [["a", 10.04]]})


def test_refunded_customers_and_ranked_months():
    from app.sql.agent import rule_based_sql
    sql = rule_based_sql("How many customers had a payment refunded?")
    assert "o.status = 'refunded'" in sql and "FROM customers c" not in sql
    sql = rule_based_sql("Top monthly revenue")
    assert "ORDER BY 2 DESC LIMIT 10" in sql
    assert "ORDER BY 1" in rule_based_sql("Revenue by month")


def test_signup_status_word_and_ranked_period_chart():
    from app.sql.agent import chart_spec, rule_based_sql
    import pytest
    with pytest.raises(ValueError):
        rule_based_sql("How many customers completed signup?")
    assert "o.status = 'cancelled'" in rule_based_sql("How many customers cancelled a transaction in 2025?")
    assert chart_spec(["month", "revenue"], [["2024-05", 9], ["2024-01", 8], ["2024-03", 7]])["type"] == "bar"
    assert chart_spec(["month", "revenue"], [["2024-01", 9], ["2024-02", 8], ["2024-03", 7]])["type"] == "line"


def test_refund_wins_over_completed_signup():
    from app.sql.agent import rule_based_sql
    sql = rule_based_sql("How many customers who completed signup had a payment refunded?")
    assert "o.status = 'refunded'" in sql


def test_excluded_statuses_are_not_selected():
    from app.sql.agent import rule_based_sql
    for q in ("How many completed orders, excluding refunded ones?",
              "Count completed orders except cancelled or refunded"):
        assert "o.status = 'completed'" in rule_based_sql(q)


def test_exclusion_only_questions():
    import pytest
    from app.sql.agent import rule_based_sql
    sql = rule_based_sql("Count orders excluding cancelled orders")
    assert "o.status NOT IN ('cancelled')" in sql and "= 'completed'" not in sql
    with pytest.raises(ValueError):
        rule_based_sql("How many customers have not completed signup?")


def test_comma_after_exclusion_is_not_a_status_list():
    from app.sql.agent import rule_based_sql
    import pytest
    for q in ("Excluding cancelled, completed orders by month",
              "How many orders are left after excluding cancelled, refunded orders?",
              "How many customers without refunded orders?"):
        with pytest.raises(ValueError):
            rule_based_sql(q)


def test_refund_topic_with_unrelated_exclusion_is_rejected():
    import pytest
    from app.sql.agent import rule_based_sql
    with pytest.raises(ValueError):
        rule_based_sql("Count orders with refunds excluding cancelled orders")
    assert "NOT IN ('refunded')" in rule_based_sql("Count orders excluding refunded orders")
