"""Exercise tool arguments and provenance without a simulator or model download."""

import unittest

import cee_l25_agents as agents


class AgentTest(unittest.TestCase):
    """Check numeric text at the boundaries of the agent harness."""

    def test_exact_hours(self) -> None:
        """Validate the decimal before converting a whole hour to an integer."""

        def sample(hour: int) -> dict:
            return {"hour": hour}

        self.assertEqual(agents.cast(sample, {"hour": "6.0"}), {"hour": 6})
        self.assertEqual(agents.cast(sample, {"hour": "9007199254740993"})["hour"], 2**53 + 1)
        for hour in ("6.0000000000000001", "1e-500", "nan", "inf", "6am"):
            with self.subTest(hour=hour), self.assertRaises(agents.ToolInputError):
                agents.cast(sample, {"hour": hour})

    def test_effective_call(self) -> None:
        """A replay must never silently truncate a recorded time."""
        call = {"failed": False, "name": "get_pressure", "args": {"junction": "n1", "hour": 6.1}}
        with self.assertRaises(agents.ToolInputError):
            agents.effective(call)

    def test_precision_of_evidence(self) -> None:
        """A negative exponent scales the tolerance of a typed calculator operand."""
        self.assertEqual(agents.typed("2.00e-3"), (0.002, 0.000005))
        self.assertEqual(agents.typed("1.20e2"), (120, 0.5))
        self.assertIsNone(agents.typed("1e-500"))
        self.assertIsNone(agents.typed("NaN"))

    def test_scientific_notation(self) -> None:
        """The exponent belongs to the answer in both scoring paths."""
        text = "ANSWER: 2.5e-2 m"
        answer = agents.parse(text)
        self.assertEqual(answer["value"], 0.025)
        self.assertEqual(answer["unit"], "m")
        q = {"unit": "m", "inputs": []}
        self.assertEqual(agents.read_loosely(q, "reading 2.5e-2 m"), answer)
        self.assertIsNone(agents.parse("ANSWER: 1e500 m"))
        self.assertIsNone(agents.read_loosely(q, "reading 1e500 m"))

    def test_calculator_overflow(self) -> None:
        """Finite arguments can still overflow when combined."""
        tools = object.__new__(agents.Tools)
        with self.assertRaises(agents.ToolInputError):
            tools.difference(1e308, -1e308)
        with self.assertRaises(agents.ToolInputError):
            tools.convert(1e308, "m", "kPa")
