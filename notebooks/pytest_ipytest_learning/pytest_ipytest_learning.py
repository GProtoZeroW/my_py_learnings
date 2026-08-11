# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: -all
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.4
#   kernelspec:
#     display_name: .venv
#     language: python
#     name: python3
# ---

# %% [markdown]
# ## Pytest 101 — pytest mechanics and the first TDD loop
#
# Scope: what a test *is*, how pytest decides pass or fail, how `ipytest` runs
# that inside a notebook, and one complete red → green cycle.
#
# Out of scope here: corner cases, fixtures, mocks, and the different kinds of
# test. Those come later, each in its own part.

# %%
import os
import sys

import ipytest
import numpy as np
import pandas as pd
import pytest
from loguru import logger

CONSOLE_LOG_LEVEL = "DEBUG"

logger.remove()          # drop the default stderr handler; without this you get doubles
logger.add(
    sys.stdout,
    format="<level>{level: <8}</level> | <level>{message}</level> | "
           "<cyan>{name}</cyan>:<cyan>{function}</cyan> | "
           "<green>{time:HH:mm:ss.SSS}</green>",
    level=CONSOLE_LOG_LEVEL,
    colorize=True,
    enqueue=False,       # must stay False in Jupyter
    backtrace=True,
    diagnose=True,
)

ipytest.autoconfig()

logger.success("loguru: console only")
print("numpy ", np.__version__)
print("pandas", pd.__version__)
print("pytest", pytest.__version__)
print("cwd   ", os.getcwd())


# %% [markdown]
# ### What test-driven development is
#
# In test-driven development the assertions about required behavior are written
# **before** the code that satisfies them. The tests are the requirements
# document, in executable form.
#
# TDD is not in tension with handling corner cases, which is what most people
# picture when they think of testing code. It pins down the **nominal**
# behavior first — what the code needs to do, as specified — so the
# implementation has something concrete to be measured against. Corner cases
# are then added deliberately, as further claims, rather than discovered by
# accident.
#
# TDD is odd if you have a background in test, hardware or software. There, the
# thing under test already exists, and the goal is to confirm its behavior after
# the fact and then stress it. In TDD the requirements themselves are written as
# a contract, and that contract checks that what gets built meets the intended
# behavior — before stress testing enters the picture at all.
#
# The step that has no bench analogue is **watching the test fail first**. On a
# bench, a probe that is not connected can be seen. In software it cannot: a
# test that passes before the implementation exists is measuring nothing, and
# nothing about its source code will say so. The red step is the only proof that
# the test is reaching the code it claims to test.

# %% [markdown]
# ### The worked example: `normalize`
#
# `normalize` is a good example precisely because the word is ambiguous, and the
# ambiguity is invisible until someone writes the assertions down.
#
# **Vector normalization** divides by the L2 norm, $x / \lVert x \rVert_2$,
# producing a unit vector — same direction, length 1. This is the meaning most
# people who have taken a physics class reach for first: basis vectors,
# wavefunctions, direction cosines, and so on. It generalizes to any Lp norm
# (see <https://en.wikipedia.org/wiki/Lp_space>); L1 divides by the sum of
# absolute values, L∞ by the largest absolute value.
#
# **Min–max scaling** (what we are after here) maps values onto the interval
# [0, 1] by `(x - min) / (max - min)`. This comes from feature preprocessing and
# image work. It is **not** an Lp norm, and not a norm at all — it is an affine
# rescaling that depends on both endpoints of the data, and it is not
# homogeneous: doubling the input does not double the output. So while it is
# commonly called normalization, it is not a member of the Lp family.
#
# Both are legitimate. Only one satisfies the spec written below. The exercise
# is:
#
# 1. Write the spec as three tests, with no implementation at all → **red**
#    (failing, because nothing is implemented).
# 2. Supply an L2 implementation: correct code, wrong operation → **still red**.
# 3. Supply the min–max implementation the spec actually describes → **green**.

# %% [markdown]
# ### How pytest finds and runs a test
#
# pytest's contract is small. There is no registration step and no base class —
# everything is done by naming convention and introspection.
#
# 1. **Collection.** pytest imports files matching `test_*.py` or `*_test.py`.
#    Inside them it collects functions named `test_*`, and classes named
#    `Test*`, searching those classes for `test_*` methods.
# 2. **Execution.** Each collected test is called.
# 3. **Verdict.** If the call *returns*, it passed. If **any** exception
#    escapes, it failed.
#
# Step 3 is the part worth memorizing. `AssertionError` has no special status —
# `TypeError`, `KeyError`, and `NameError` fail a test just as well. `assert` is
# simply the cheapest way to raise. A test with no `assert` at all is legal and
# meaningful: it passes as long as nothing blew up.
#
# **FAILED vs ERROR.** An exception raised inside the test body is FAILED. An
# exception raised while *preparing* the test — during import, or during fixture
# setup — is ERROR, meaning the test never ran at all. Same red, different
# meaning.
#
# **Test classes are pure namespaces.** No base class, no `setUp`, no
# inheritance, and `self` is usually unused. A class buys three things: marks
# applied to the class hit every method, the node ID gains a segment
# (`file.py::TestNormalize::test_x`) so the group can be selected, and fixtures
# can be scoped to it. One hard rule: a test class must **not** define
# `__init__`, or pytest silently skips the whole class.
#
# **Assertion rewriting** is what makes plain `assert` usable. pytest rewrites
# assert statements at import time so a failure reports the values of the
# sub-expressions rather than a bare `AssertionError`. That is why pytest does
# not need `unittest`'s method-per-comparison API, and it is what makes a red
# test diagnostic rather than merely red.
#
# **Unit, integration, and regression are not pytest concepts.** pytest has no
# notion of them. They describe what a test points at and why it exists, and are
# expressed by convention — file layout, or markers. Structurally every one of
# them is the same `def test_` with the same `assert`.

# %% [markdown]
# ### How ipytest runs pytest inside a notebook
#
# pytest expects files on disk. A notebook has cells. `ipytest` bridges that:
#
# 1. `ipytest.autoconfig()` registers the `%%ipytest` cell magic (which does not
#    exist until then) and installs the assertion-rewriting hook that a terminal
#    pytest run would install for itself.
# 2. When tests are run, ipytest writes a temporary module file — the
#    `t_<uuid>.py` seen in node IDs — into the current working directory and
#    hands it to pytest, so pytest has something to collect.
# 3. Tests defined in cells live in the `__main__` module, and ipytest collects
#    from there.
#
# **`%%ipytest`** must be the **literal first line** of a cell. It does three
# things in order: deletes every name matching `[Tt]est*` from the namespace,
# executes the cell body, then runs pytest. The cleaning step means only that
# cell's tests run — and means a later `%%ipytest` cell wipes out test classes
# defined by an earlier one.
#
# In a jupytext percent file the `# %%` cell marker sits above the magic and
# jupytext strips it on conversion, so the file is correct. Pasting those two
# lines into a live cell, however, produces
# `UsageError: Line magic function %%ipytest not found`, because IPython saw the
# magic on line 2 and parsed it as a *line* magic.
#
# **Failures do not raise by default** (`raise_on_error=False`), so a
# Restart-and-Run-All passes straight through a red cell. That is deliberate
# here: a red cell is an artifact of the lesson, not a mess to clean up.
#
# **Logging during a run.** pytest captures output at the file-descriptor level
# while tests execute, so log lines emitted from inside a test or from the code
# under test are swallowed and only replayed on failure. Pass `-s` to turn
# capture off — `ipytest.run("-s")` — when the log stream is what you want to
# see.

# %% [markdown]
# ### Step 1 — the spec, with no implementation
#
# Three claims about a function that does not exist yet. Expect three failures,
# all `NameError`. That specific error is the point: a test failing because the
# name is not defined says nothing about an implementation — it says the test is
# reaching for something real. It is the one thing that can never be observed
# again once the function exists.

# %%
# %%ipytest

class TestNormalize:
    """Spec for a function `normalize(arr)` that does not exist yet.

    Claim: given a 1-D numeric array, return an array scaled so the
    values run from 0.0 to 1.0 inclusive.
    """

    def test_scales_to_unit_range(self):
        result = normalize(np.array([0.0, 5.0, 10.0]))
        assert result.min() == 0.0
        assert result.max() == 1.0

    def test_preserves_relative_spacing(self):
        result = normalize(np.array([0.0, 5.0, 10.0]))
        assert result[1] == pytest.approx(0.5)

    def test_returns_ndarray_not_list(self):
        result = normalize(np.array([1.0, 2.0, 3.0]))
        assert isinstance(result, np.ndarray)


# %% [markdown]
# ### Step 2 — correct code, wrong operation
#
# Nothing below is buggy. $x / \lVert x \rVert_2$ is a textbook unit-vector
# normalization. It simply is not what the spec asks for.

# %%
def normalize(x):
    """Bad on purpose — not because it is not a normalization, but because it is
    the L2 (physics) norm rather than the min-max scaling the spec requires."""
    scale = np.linalg.norm(x)
    logger.debug(f"L2 normalize: n={x.size}, ||x||2={scale:.4f}")
    return x / scale


# %%
ipytest.run()


# %% [markdown]
# Two failed, one passed.
#
# On `[0, 5, 10]` the L2 norm is √125 ≈ 11.18, giving `[0, 0.447, 0.894]`. The
# maximum is 0.894, not 1.0, and the middle element is 0.447, not 0.5 — so
# `test_scales_to_unit_range` and `test_preserves_relative_spacing` both fail,
# and their messages point straight at the numbers.
#
# `test_returns_ndarray_not_list` **passes**, against an implementation the
# other two tests just rejected. It is a weak assertion: it constrains the
# container type and says nothing about the values, so almost any function
# returning an array satisfies it. Green does not mean correct; it means every
# claim that was thought of and written down is satisfied. Weak claims are cheap
# to satisfy.

# %% [markdown]
# ### Step 3 — the implementation the spec describes

# %%
def normalize(x):
    """Min-max scaling: map the values of x onto the interval [0, 1]."""
    min_val = x.min()
    max_val = x.max()
    scale = max_val - min_val
    logger.debug(f"min-max normalize: min={min_val}, max={max_val}, scale={scale}")

    return (x - min_val) / scale


# %%
ipytest.run()


# %% [markdown]
# Three passed — the loop is closed.
#
# One thing to note and leave alone for now: `scale` is zero whenever every
# element of `x` is identical, and nothing in the spec says what should happen
# then. That is a corner case, and corner cases come next. It is recorded here
# rather than fixed, because deciding the behavior is a design question, and the
# point of writing it down first is to make the decision visible instead of
# accidental.


# %% [markdown]
# ## Pytest 102 — corner cases and the input contract
#
# Scope: moving from "what must this code do with good input" to "how can this
# break, and what should happen when it does." The mechanics are identical —
# same `def test_`, same `assert` — so what changes is which inputs get chosen
# and what the function promises to do about them.
#
# Out of scope here: fixtures and mocks, and turning a set of similar cases into
# a table.

# %% [markdown]
# ### Notes on corner cases
#
# Corner-case testing is not a different category of test from what part 101
# did. Every test so far is a unit test: `normalize` is one function with no
# collaborators, tested in isolation. "Unit" describes the *scope* of what is
# under test, not how harsh the inputs are. What changes here is only the choice
# of input.
#
# Nor is it separate from TDD. It is better thought of as round two of the same
# loop: the first round asks a design question — what must this do — and the
# second asks a test-engineering question — how does this break, and what
# happens when it does. The two rounds feed back into each other, and that
# feedback is where design and testing have to agree.
#
# That agreement is a real negotiation with two failure modes. A test can be
# unrealistically strict, demanding behavior no caller needs, in which case the
# test is wrong. Or the implementation can be quietly permissive, accepting
# things the design never intended, in which case the code is wrong. Deciding
# which is which is a design act, not a debugging act.
#
# The spec below is one side of exactly such a decision: **only a numpy array is
# accepted, and a list is a `TypeError`.** The other side is equally defensible
# — accept a list, convert it internally, and hold the converted array to every
# other requirement already written. Both are coherent contracts. What is not
# coherent is having the test assert one and the implementation do the other.

# %% [markdown]
# ### Step 1 — see the failure before writing the test
#
# The implementation from part 101 is still in the namespace. Two inputs it was
# never told about:

# %%
logger.info("constant array and nan input, undefended implementation")

constant_result = normalize(np.full(3, 5.0))
logger.warning(f"constant array -> {constant_result}")

nan_result = normalize(np.array([0.0, np.nan, 10.0]))
logger.warning(f"nan in input   -> {nan_result}")

# %% [markdown]
# **Neither one raises.** numpy does not raise `ZeroDivisionError` on arrays;
# `0.0 / 0.0` is `nan`, a `RuntimeWarning` is emitted, and execution continues.
# The function returns an array of `nan` and the caller carries on with it.
#
# A silent wrong answer that propagates downstream is worse than a crash, and it
# is the failure mode these tests exist to catch. Note also that logging is the
# right tool *here* precisely because nothing raises — once the function is
# defended, the exception carries the message and a log line would be duplicate
# reporting.

# %% [markdown]
# ### How the suite accumulates across cells
#
# Part 101 used `%%ipytest`, which cleans the namespace before running. If every
# spec cell used the magic, each one would delete the last, and only the newest
# tests would ever run. From here on the notebook uses a different split:
#
# | Cell type | What it does |
# |---|---|
# | `%%ipytest` + tests | deletes all `[Tt]est*` names, defines these tests, runs them |
# | plain cell + tests | defines the tests, runs nothing |
# | `ipytest.run()` | runs every test currently defined in the notebook |
#
# So a **plain cell defines** and a separate **`ipytest.run()` executes**.
# Because `run()` does no cleaning, every class defined in any earlier plain
# cell is still there and still runs. The suite grows as the notebook proceeds,
# which is what makes later parts meaningful — by part 107 a single `run()`
# executes everything written from part 101 onward.
#
# The one consequence to remember: the `%%ipytest` cell in part 101 is now the
# only magic cell in the notebook, and **re-running it deletes every test
# defined after it** until those cells are re-executed. If a run suddenly shows
# far fewer tests than expected, that is why.

# %% [markdown]
# ### Step 2 — the corner-case spec
#
# A plain cell, so `TestNormalize` from part 101 survives and both classes run
# together.

# %%
class TestNormalizeCornerCases:
    """What normalize must do with input it cannot meaningfully scale."""

    def test_constant_array_raises(self):
        with pytest.raises(ValueError):
            normalize(np.full(3, 5.0))

    def test_empty_array_raises(self):
        with pytest.raises(ValueError):
            normalize(np.array([]))

    def test_nan_input_raises(self):
        with pytest.raises(ValueError):
            normalize(np.array([0.0, np.nan, 10.0]))

    def test_non_array_input_raises_type_error(self):
        with pytest.raises(TypeError):
            normalize([0.0, 5.0, 10.0])


# %%
ipytest.run()


# %% [markdown]
# ### How `pytest.raises` works
#
# Normally an escaping exception fails a test. `pytest.raises` inverts that for
# one block:
#
# 1. The `with` block runs.
# 2. If the named exception (or a subclass) is raised, it is **caught and
#    swallowed**, and the test continues past the block.
# 3. If a *different* exception is raised, it is not caught — it escapes and
#    fails the test in the ordinary way.
# 4. If **nothing** is raised, `pytest.raises` itself fails the test with
#    `DID NOT RAISE`.
#
# Point 3 is why the exception type in the test is a real claim, not a
# formality. Demanding `TypeError` and receiving `AttributeError` is a failure,
# and correctly so: the wrong error is a bug even though something did blow up.
#
# Point 4 is a third distinct failure mode, after `NameError` and a wrong value.
# Nothing went wrong at runtime; a promise simply was not kept.
#
# Two forms worth knowing now. Binding the result gives access to the exception
# object for further assertions:
#
# ```python
# with pytest.raises(ValueError) as exc:
#     normalize(np.full(3, 5.0))
# assert "constant" in str(exc.value)
# ```
#
# and a tuple accepts any of several types:
# `pytest.raises((TypeError, ValueError))`.

# %% [markdown]
# ### Reading the result
#
# Seven tests now: three from part 101, four new. Three of the four corner cases
# fail, in three different ways.
#
# `test_constant_array_raises` and `test_nan_input_raises` report
# **`DID NOT RAISE ValueError`** — case 4 above.
#
# `test_non_array_input_raises_type_error` fails with
# `AttributeError: 'list' object has no attribute 'min'` — case 3. A list *does*
# fail, but with an error that leaks an implementation detail and tells the
# caller nothing about what they did wrong.
#
# `test_empty_array_raises` **passes**, and it should not be trusted.
# `np.array([]).min()` raises `ValueError: zero-size array to reduction
# operation minimum which has no identity` — numpy raised it, not this code. The
# test is green by accident: it is currently testing numpy's behavior while
# claiming to test `normalize`.

# %% [markdown]
# ### Step 3 — the defended implementation
#
# Two ordering constraints are forced by numpy rather than chosen:
#
# - dtype must be checked **before** `np.isfinite`, which raises `TypeError` on
#   object-dtype arrays,
# - emptiness must be checked **before** `min()`, or numpy raises first and the
#   intended message never runs.
#
# The constant check must come after `min`/`max` because it is defined in terms
# of them. Note also which exception goes where: a wrong *type* is `TypeError`,
# a correct type carrying a bad *value* is `ValueError`. That is a Python-wide
# convention, and it is what lets a caller write two `except` clauses that mean
# two different things.

# %%
def normalize(x):
    """Min-max scaling: map the values of x onto the interval [0, 1].

    Parameters
    ----------
    x : np.ndarray
        1-D array of finite numeric values, not all identical.

    Returns
    -------
    np.ndarray
        Float array of the same shape, with min 0.0 and max 1.0.

    Raises
    ------
    TypeError
        If x is not an ndarray, or its dtype is not numeric.
    ValueError
        If x is not 1-D, is empty, contains nan or inf, or is constant.
    """
    logger.debug(f"normalize called with {type(x).__name__}")

    if not isinstance(x, np.ndarray):
        raise TypeError(
            f"x must be a numpy ndarray, got {type(x).__name__}; "
            f"call np.asarray(x) first if you meant to convert"
        )

    if not np.issubdtype(x.dtype, np.number):
        raise TypeError(f"x must have a numeric dtype, got {x.dtype}")

    if x.ndim != 1:
        raise ValueError(f"x must be 1-D, got {x.ndim}-D with shape {x.shape}")

    if x.size == 0:
        raise ValueError("x must not be empty")

    if not np.isfinite(x).all():
        bad = np.flatnonzero(~np.isfinite(x))
        raise ValueError(f"x must be finite; nan or inf at index/indices {bad.tolist()}")

    min_val = x.min()
    max_val = x.max()
    scale = max_val - min_val

    if scale == 0:
        raise ValueError(
            f"x is constant (every element is {min_val}); "
            f"there is no range to scale by"
        )

    logger.debug(f"normalize: n={x.size}, min={min_val}, max={max_val}, scale={scale}")
    return (x - min_val) / scale


# %%
ipytest.run()


# %% [markdown]
# Seven passed.
#
# Three things this version does beyond raising at the right moments.
#
# **The messages locate the problem.** `nan or inf at index/indices [1]` beats
# "there is a nan somewhere in your 10,000-element array," and it costs nothing,
# because computing it happens only on the failure path.
#
# **The `TypeError` names the fix.** Telling the caller to use `np.asarray` is
# what turns a rejection into a redirection. When a function is strict, most
# user contact is with its failures, so the error text is the interaction
# surface.
#
# **The docstring states the contract in both directions.** The `Raises` section
# and the corner-case class are two descriptions of the same promise — one for
# readers, one executable. If they drift apart, the tests notice.
#
# On logging: the defended version logs on entry and on success, and logs
# nothing at the raise sites. Logging and raising the same fact reports it
# twice, and the exception is already the message. Log what does not raise.


# %% [markdown]
# ## Pytest 103 — fixtures, parametrize, and inexact data
#
# Scope: four features that remove duplication from the specs already written
# and let claims be made about data whose exact values are unknown.
#
# - **fixtures** — named, reusable setup, requested by parameter name
# - **scope** — how often a fixture is rebuilt, and why that decides whether
#   tests are independent
# - **`parametrize`** — one test method, many cases
# - **`pytest.approx`** — asserting on values that are close rather than equal
#
# Out of scope here: `yield` fixtures with teardown, `autouse`, fixture
# `params`, and `conftest.py`.

# %% [markdown]
# ### Why fixtures matter to TDD
#
# A fixture is less a testing feature than a **naming** feature. It gives the
# inputs of a spec a name and a single definition. That matters for TDD
# specifically: when the spec is the requirements document, duplicated setup
# means the same requirement has been stated in several places, and those
# statements can drift apart.
#
# There is a second payoff. Once the inputs have names, a spec reads as prose
# about the requirement rather than as array-construction code, and it becomes
# possible to see whether the claim being made is the claim that was intended.

# %%
@pytest.fixture
def ramp():
    """The canonical well-behaved input: 1-D, finite, non-constant."""
    return np.array([0.0, 5.0, 10.0])


@pytest.fixture
def noisy_ramp():
    """A linear ramp with additive gaussian noise.

    The generator is seeded. An unseeded fixture makes failures
    unreproducible, which means the test is not a test.
    """
    rng = np.random.default_rng(42)
    clean = np.linspace(0.0, 10.0, 100)
    return clean + rng.normal(0.0, 0.05, clean.size)


class TestFixtureBasics:
    """The same claims as TestNormalize, with the input named instead of built."""

    def test_scales_to_unit_range(self, ramp):
        result = normalize(ramp)
        assert result.min() == 0.0
        assert result.max() == 1.0

    def test_the_parameter_name_selects_the_fixture(self, ramp, noisy_ramp):
        """Nothing but the parameter names routes the data. A test can ask for
        several fixtures, and gets exactly the ones it names."""
        assert ramp.size == 3
        assert noisy_ramp.size == 100

    def test_a_mutates_the_fixture(self, ramp):
        ramp[0] = 999.0
        assert ramp[0] == 999.0

    def test_b_gets_a_fresh_one(self, ramp):
        """Proof that the fixture function is re-run per test, not shared."""
        assert ramp[0] == 0.0


# %% [markdown]
# ### How the wiring works
#
# The connection between a fixture and a test is made by **name matching**, and
# nothing else. There is no import, no registration call, and no argument passed
# at any call site. What pytest does with
# `def test_scales_to_unit_range(self, ramp)`:
#
# 1. **Collection.** pytest reads the method's signature by introspection. It
#    discards `self` and treats every remaining parameter name as a *fixture
#    request* — here, `["ramp"]`.
# 2. **Lookup.** For each name, pytest searches for a fixture registered under
#    exactly that string. The search runs innermost outward: the test class,
#    then the module, then each `conftest.py` walking up the directory tree,
#    then plugins. First match wins.
# 3. **Setup.** The matched fixture function is called. If that function has
#    parameters of its own, step 2 runs again for each of them first — fixtures
#    request fixtures by the same rule.
# 4. **Injection.** The fixture's **return value**, not the function, is bound
#    to the parameter. Inside the test, `ramp` is the ndarray.
# 5. **Teardown.** After the test, anything the fixture set up is released
#    according to its scope. A plain `return` fixture has nothing to release.
#
# At the default scope, steps 3–5 happen again from scratch for the next test.
# That is the entire reason `test_b_gets_a_fresh_one` sees `0.0` after
# `test_a_mutates_the_fixture` wrote `999.0`: it did not receive a copy of the
# mutated array, it received the result of a second call to `ramp()`.
#
# Three consequences of name-based wiring:
#
# **The parameter name is load-bearing.** Renaming a fixture without renaming
# every parameter that requests it breaks those tests, and renaming a test's
# parameter silently changes which data it gets. There is no static check. The
# failure appears at setup as `fixture 'rampp' not found`, reported as **ERROR**
# rather than FAILED, because the test body never executed.
#
# **Fixture names are a shared namespace.** Anything defined in a `conftest.py`
# is visible to every test file beneath it. A fixture named `data` there will
# supply *any* test whose parameter happens to be called `data`, intended or
# not. Specific names — `noisy_ramp`, not `arr` — are a real defense.
#
# **Requesting a fixture is what causes it to exist.** A fixture nothing asks
# for never runs, so an unused one costs nothing. The exception is
# `autouse=True`, which applies a fixture to every test in scope without being
# named — worth avoiding until there is a reason, because it breaks the rule
# that a test's signature lists everything it depends on.

# %% [markdown]
# ### Selecting a subset with `-k`
#
# `ipytest.run()` with no arguments runs everything defined so far. Any argument
# passed to `run()` goes straight through to pytest, and `-k` filters by node ID
# substring:
#
# ```python
# ipytest.run("-k", "TestFixtureBasics")   # only that class
# ipytest.run("-k", "noisy")               # any test whose ID contains "noisy"
# ipytest.run("-k", "not Scope")           # everything except matches
# ipytest.run("-v")                        # verbose: one line per test
# ```
#
# The match is against the whole node ID — file, class, method — so a class name
# selects the group and a method-name fragment selects across classes. Boolean
# expressions with `and`, `or`, and `not` are supported.
#
# Used below to keep the output focused while a section is being written. The
# full suite is still run at the end of each part.

# %%
ipytest.run("-k", "TestFixtureBasics")


# %% [markdown]
# ### Scope — the feature that decides test independence
#
# `@pytest.fixture` defaults to `scope="function"`: the body runs again for
# every test that asks for it.
#
# The other scopes — `class`, `module`, `session` — build **once** and hand the
# *same object* to every test in that scope. That is a performance decision with
# a correctness consequence: the moment a test mutates a shared fixture, the
# tests stop being independent and start depending on execution order.
#
# The two classes below are identical except for the scope of the fixture they
# request. One passes, one does not.

# %%
@pytest.fixture(scope="function")
def per_test_config():
    return {"offset": 0.0}


@pytest.fixture(scope="session")
def shared_config():
    return {"offset": 0.0}


class TestFunctionScopeIsIsolated:
    def test_a_mutates(self, per_test_config):
        per_test_config["offset"] = 99.0
        assert per_test_config["offset"] == 99.0

    def test_b_sees_clean(self, per_test_config):
        assert per_test_config["offset"] == 0.0


class TestSessionScopeLeaks:
    def test_a_mutates(self, shared_config):
        shared_config["offset"] = 99.0
        assert shared_config["offset"] == 99.0

    def test_b_sees_clean(self, shared_config):
        """Fails — and would pass if it ran first. That is the whole problem."""
        assert shared_config["offset"] == 0.0


# %%
ipytest.run("-k", "Scope")


# %% [markdown]
# `TestSessionScopeLeaks::test_b_sees_clean` fails with `assert 99.0 == 0.0`.
# Nothing about that test is wrong in isolation — it fails because of what
# another test did. Reverse the two method definitions and it goes green, which
# is the definition of an order-dependent suite.
#
# The rule that follows: **a fixture with a scope wider than `function` must
# hand out something nobody mutates**, or must rebuild itself. Immutable values
# are safe. Dictionaries, arrays, and DataFrames are not, unless the fixture
# copies before handing them over.
#
# Shared mutable state does not need a fixture to cause this. A module-level
# cache, a registry that tests write into, or a global config are the same
# problem without the scope keyword. Part 107 covers how to detect it.

# %% [markdown]
# ### Removing a test from the notebook suite
#
# `TestSessionScopeLeaks` is deliberately red. Left in place it would show up in
# every later run, so it is removed now that it has made its point.
#
# In a test file this would be deleting the class. In a notebook the equivalent
# is `del`, which removes the name from the namespace — after which
# `ipytest.run()` no longer finds it, because `run()` collects whatever is
# defined at the moment it is called.
#
# This is worth having as a deliberate habit rather than an afterthought. A
# notebook accumulates definitions, and a class that was superseded or was only
# ever a demonstration will keep running and keep producing noise until it is
# explicitly deleted.

# %%
del TestSessionScopeLeaks
del TestFunctionScopeIsIsolated

ipytest.run("-k", "Scope")          # nothing left to collect


# %% [markdown]
# ### Parametrize — one method, many cases
#
# `TestNormalizeCornerCases` from part 102 is four methods that differ only in
# their input and expected exception. That is a table pretending to be code.
# `@pytest.mark.parametrize` lets it be a table.
#
# In TDD terms, the parametrized table *is* the requirements table, and adding a
# requirement becomes one line.

# %% [markdown]
# ### How `parametrize` works
#
# `@pytest.mark.parametrize(argnames, argvalues, ids=...)` is applied to a test
# and expands it at **collection** time:
#
# 1. `argnames` is a comma-separated string of parameter names, matching
#    parameters in the test signature: `"label,bad,expected"`.
# 2. `argvalues` is a sequence of tuples, one per case, each the same length as
#    `argnames`.
# 3. pytest generates **one independent test per tuple**, each with its own node
#    ID, its own pass/fail, and its own fixture setup.
# 4. `ids` supplies the label that appears in the node ID —
#    `test_rejected[nan]`. Without it pytest generates something from the values,
#    which is unreadable for arrays.
#
# Point 3 is the reason this is not a `for` loop inside one test. A loop stops
# at the first failure and reports one result; parametrize reports every case
# independently, so a run says exactly which inputs are broken.
#
# Parametrize composes with fixtures — a parametrized test can still request
# fixtures by name — and stacking two `parametrize` decorators produces the
# cartesian product of their cases. Applied to a class, every method in it is
# parametrized.

# %%
BAD_INPUTS = [
    # label,      input,                          expected exception
    ("constant",  np.full(3, 5.0),                ValueError),
    ("empty",     np.array([]),                   ValueError),
    ("nan",       np.array([0.0, np.nan, 10.0]),  ValueError),
    ("inf",       np.array([0.0, np.inf, 10.0]),  ValueError),
    ("2d",        np.zeros((2, 2)),               ValueError),
    ("list",      [0.0, 5.0, 10.0],               TypeError),
    ("strings",   np.array(["a", "b"]),           TypeError),
]


class TestBadInput:
    """The part-102 corner cases as a table, plus two that were never written."""

    @pytest.mark.parametrize("label,bad,expected", BAD_INPUTS,
                             ids=[case[0] for case in BAD_INPUTS])
    def test_rejected(self, label, bad, expected):
        with pytest.raises(expected):
            normalize(bad)


# %%
del TestNormalizeCornerCases          # superseded by the table above

ipytest.run("-k", "TestBadInput")


# %% [markdown]
# Seven cases, seven results, each named in the output.
#
# Two of them — `inf` and `strings` — were never in the original corner-case
# class. They were cheap to add once the shape was a table, and both were
# already handled. That is the usual pattern: parametrize does not just shorten
# the spec, it lowers the cost of stating a requirement, and requirements that
# are cheap to state get stated.

# %% [markdown]
# ### How `pytest.approx` works
#
# Real inputs are rarely exact. Instrument readings carry noise; floating-point
# arithmetic carries rounding. `0.1 + 0.2 == 0.3` is `False` in every IEEE-754
# language — the same problem as a noisy reading, where the value obtained is
# close to the value wanted but not bit-identical, so `==` is the wrong
# operator.
#
# `pytest.approx(expected)` returns an object whose `__eq__` compares with a
# tolerance instead of exactly. Two knobs:
#
# - `rel` — relative tolerance, default `1e-6`, scaling with the magnitude of
#   the expected value.
# - `abs` — absolute tolerance, default `1e-12`, a fixed window.
#
# A value matches if it falls inside **either** tolerance. The consequence worth
# memorizing: when the expected value is `0.0`, the relative tolerance is
# `1e-6 × 0 = 0` and contributes nothing, so the comparison falls back to the
# default absolute tolerance of `1e-12` — far tighter than most accumulated
# float error. **Near zero, pass `abs=` explicitly.** `pytest.approx(0.0)`
# matches `1e-13` and rejects `1e-11`.
#
# `approx` also works elementwise on numpy arrays, lists, and dicts, so a whole
# array can be compared in one assertion. It belongs on the **right** of the
# `==`, since that is the object carrying the tolerance.

# %% [markdown]
# ### Asserting on data whose values are unknown
#
# The harder half is not the tolerance, it is deciding what to claim. With noisy
# input the expected output cannot be written down at all. The move is to assert
# a **property that holds regardless of the data**, and there are three kinds:
#
# **Exact invariants.** `normalize` guarantees the output minimum is exactly
# `0.0` and the maximum exactly `1.0` — not approximately. The minimum element
# maps to `(min - min) / scale`, exactly zero, and the maximum to
# `scale / scale`, exactly one, since both use the same `scale`. Noise cannot
# disturb either. An exact claim about inexact data is worth more than a
# tolerant one, so these are worth looking for first.
#
# **Structural invariants.** Min–max scaling is monotonic, so it cannot reorder
# the data. `argsort` before and after must be identical — a claim that says
# nothing about any individual value.
#
# **Round-trip.** The inverse transform must recover the input, within
# tolerance. Round-trip properties are high value because they check a whole
# pipeline against itself without needing an independent oracle.
#
# Recognizing invariants is also the doorway to property-based testing, where a
# framework generates the data and the test states only the law.

# %%
class TestNoisyInput:
    """Claims that hold for any noisy ramp, without knowing its values."""

    def test_endpoints_are_exact(self, noisy_ramp):
        """Exactly 0.0 and 1.0 — not approx. The endpoints map to themselves."""
        result = normalize(noisy_ramp)
        assert result.min() == 0.0
        assert result.max() == 1.0

    def test_ordering_is_preserved(self, noisy_ramp):
        """Monotonic transform: the sort order cannot change."""
        result = normalize(noisy_ramp)
        assert np.array_equal(np.argsort(result), np.argsort(noisy_ramp))

    def test_mean_sits_near_the_middle(self, noisy_ramp):
        """A ramp is symmetric, so the scaled mean is near 0.5. Wide tolerance
        on purpose: this is a sanity claim, not a precise one."""
        assert normalize(noisy_ramp).mean() == pytest.approx(0.5, abs=0.02)

    def test_inverse_recovers_the_input(self, noisy_ramp):
        """Round trip. approx compares the arrays elementwise."""
        result = normalize(noisy_ramp)
        lo, hi = noisy_ramp.min(), noisy_ramp.max()
        assert result * (hi - lo) + lo == pytest.approx(noisy_ramp)


# %%
ipytest.run("-k", "TestNoisyInput")


# %% [markdown]
# ### The tolerance is a requirement, not a nuisance
#
# `abs=0.02` in `test_mean_sits_near_the_middle` is a number someone chose. That
# choice is part of the spec, and TDD says to choose it deliberately rather than
# widening it until the test goes green.
#
# Two guidelines that survive contact with real work. State the tolerance where
# the requirement lives, not where the arithmetic is convenient — if an
# instrument is accurate to 1%, the tolerance is 1%, and a test passing at 5% is
# not testing the requirement. And prefer an exact claim wherever one exists;
# reaching for `approx` when `==` would hold is a quiet loss of precision in the
# spec itself.
#
# A tolerance that is too wide is indistinguishable from a passing test. It is
# the same weakness as `assert result is not None`, wearing a number.

# %%
ipytest.run()


# %% [markdown]
# ## Pytest 104 — integration
#
# Scope: testing across a boundary. Everything so far has tested `normalize`
# alone. Now a second component uses it, and the question becomes whether the
# two work together — including whether errors from the inner one survive the
# trip out.
#
# Out of scope here: faking the boundary, which is part 106.

# %% [markdown]
# ### What makes a test an integration test
#
# Not the harshness of the input, and not the size of the data. A test is an
# integration test when it exercises **more than one component together**, where
# a component is either another piece of code written here or a real external
# dependency.
#
# By that definition `normalize(df["raw"].to_numpy())` is still a unit test —
# one function, one call, with the DataFrame merely a way of producing an array.
# The integration appears when a `normalize_column` owns the conversion, the
# column lookup, and the reassembly, and the question is whether *it* and
# `normalize` cooperate correctly.
#
# **The TDD ordering is unchanged.** The spec for the boundary is written before
# the code that spans it. What changes is that new questions become askable —
# questions about the seam rather than about either side:
#
# - does the target of the operation come out right,
# - is everything else left alone,
# - do failures from the far side arrive intact.
#
# **A note on optional dependencies.** Integration tests often need a library
# that may not be installed. `pytest.importorskip("pandas")` at the top of a
# module imports it if present and **skips the entire module** if not, so a
# suite stays green in an environment that lacks it. Skipping is not passing —
# it is reported separately as `s` — which is the honest outcome for a test that
# could not run.

# %% [markdown]
# ### Step 1 — the spec for the boundary
#
# Three claims, written before `normalize_column` exists. Note what they are
# about: not the arithmetic, which `TestNormalize` already covers, but the
# things only the seam can get wrong.

# %%
@pytest.fixture
def readings():
    """A small frame with one numeric column and one that is not."""
    return pd.DataFrame({
        "sensor": ["a", "b", "c"],
        "raw": [0.0, 5.0, 10.0],
    })


class TestNormalizeColumn:
    """Spec for `normalize_column(df, col)`, which does not exist yet."""

    def test_target_column_is_scaled(self, readings):
        out = normalize_column(readings, "raw")
        assert out["raw"].min() == 0.0
        assert out["raw"].max() == 1.0

    def test_other_columns_are_untouched(self, readings):
        out = normalize_column(readings, "raw")
        assert list(out["sensor"]) == ["a", "b", "c"]

    def test_returns_a_dataframe(self, readings):
        assert isinstance(normalize_column(readings, "raw"), pd.DataFrame)


# %%
ipytest.run("-k", "TestNormalizeColumn")


# %% [markdown]
# Three `NameError`s, as in part 101. The tests are reaching for something real.

# %% [markdown]
# ### Step 2 — the implementation

# %%
def normalize_column(df, col):
    """Return a frame with `col` min-max scaled.

    Parameters
    ----------
    df : pd.DataFrame
    col : str
        Name of a numeric column.
    """
    logger.debug(f"normalize_column: col={col!r}, shape={df.shape}")
    df[col] = normalize(df[col].to_numpy())
    return df


# %%
ipytest.run("-k", "TestNormalizeColumn")


# %% [markdown]
# Three passed.
#
# Hold onto that result. It is going to turn out to be wrong, and the reason is
# not visible from here — which is the subject of part 105.

# %% [markdown]
# ### Step 3 — errors crossing the boundary
#
# The second question a seam raises: what happens to a failure raised on the far
# side of it. `normalize` has a carefully built contract of `TypeError` and
# `ValueError`. Does any of it survive being called through `normalize_column`,
# or does it get swallowed, wrapped, or replaced with something less useful?
#
# Worth testing explicitly rather than assuming, because it is exactly the kind
# of thing that quietly regresses when someone later adds a `try/except` for an
# unrelated reason.

# %% [markdown]
# ### How `match=` works
#
# `pytest.raises(ValueError)` is satisfied by **any** `ValueError`, including
# one raised for a completely different reason. When several conditions raise
# the same class — as `normalize` does for empty, non-finite, and constant input
# — that is a weak claim.
#
# `match=` narrows it: the string is a **regular expression** searched against
# `str(exception)`. It is a search, not a full match, so a distinctive fragment
# is enough. If the exception type matches but the message does not, the test
# fails.
#
# ```python
# with pytest.raises(ValueError, match="constant"):
#     normalize(np.full(3, 5.0))
# ```
#
# Because it is a regex, characters like `(`, `)`, `[`, `.`, and `$` are
# special. Wrap a literal message in `re.escape()` rather than fighting it.
#
# The result is the difference between "it errored" and "it errored for the
# stated reason." It also couples the test to the wording of the message, which
# is a real cost — so match on the stable, meaningful fragment, not the whole
# sentence.

# %%
class TestColumnErrors:
    """Failures from the inner function must reach the caller intact."""

    def test_constant_column_raises(self):
        df = pd.DataFrame({"raw": [5.0, 5.0, 5.0]})
        with pytest.raises(ValueError, match="constant"):
            normalize_column(df, "raw")

    def test_nan_column_raises(self):
        df = pd.DataFrame({"raw": [0.0, np.nan, 10.0]})
        with pytest.raises(ValueError, match="finite"):
            normalize_column(df, "raw")

    def test_non_numeric_column_raises_type_error(self, readings):
        with pytest.raises(TypeError):
            normalize_column(readings, "sensor")

    def test_missing_column_raises_key_error(self, readings):
        """Not normalize's error at all — pandas raises it, and that is right.
        The claim is that the failure is a KeyError and not something worse."""
        with pytest.raises(KeyError):
            normalize_column(readings, "nope")


# %%
ipytest.run("-k", "TestColumnErrors")


# %% [markdown]
# Four passed.
#
# `test_missing_column_raises_key_error` is a deliberate decision recorded as a
# test. pandas raises `KeyError` for an absent column, and the choice made here
# is to let it through rather than catch and re-raise. Someone could reasonably
# choose otherwise. Writing it down means the next person changing this function
# has to decide on purpose rather than by accident.

# %%
ipytest.run()


# %% [markdown]
# ## Pytest 105 — regression testing
#
# Scope: what a regression test is, why it is a claim about *provenance* rather
# than a different kind of code, and the marker mechanics for declaring and
# selecting them.
#
# This is the first part since 101 to use a counter-example — a deliberately
# wrong implementation — because a regression test only means anything against a
# failure that actually happened.

# %% [markdown]
# ### The definition
#
# A regression test is a test written **in response to an observed failure**,
# whose job is to fail if that specific failure ever returns. Structurally it is
# identical to every other test in this notebook. What distinguishes it is
# history: someone saw the bug, and this is the artifact that stops it coming
# back.
#
# That makes provenance the important part. A regression test whose docstring
# does not record what was observed is a test nobody will dare delete and nobody
# will understand. Record the symptom, the input, and the cause.
#
# **Where it fits with TDD.** Regression is the feedback path that closes the
# loop. TDD produces tests from requirements; regression produces tests from
# reality. Every bug that reaches a user is a requirement nobody wrote down, and
# the correct response is not just to fix the code — it is to add the missing
# requirement to the spec so it is checked forever after. The cycle:
#
# 1. A failure is observed in use.
# 2. A test is written that **reproduces** it → red. Not optional: without it
#    there is no evidence the diagnosis is right.
# 3. The code is fixed → green.
# 4. The test stays, marked with where it came from.
#
# Steps 2 and 3 are red-green exactly as in part 101. The only difference is
# that the requirement was discovered rather than designed.

# %% [markdown]
# ### The observed failure
#
# Reported in use: after calling `normalize_column`, the caller's original
# readings were gone. The frame that went in came back scaled.

# %%
observed = pd.DataFrame({"sensor": ["a", "b", "c"], "raw": [0.0, 5.0, 10.0]})
logger.info(f"before: {observed['raw'].tolist()}")

_ = normalize_column(observed, "raw")

logger.error(f"after:  {observed['raw'].tolist()}")

# %% [markdown]
# The caller's frame was mutated in place. `df[col] = ...` assigns into the
# frame that was passed in, and returning `df` disguises it — the function looks
# like it produces a new value while actually modifying its argument.
#
# **Every test in `TestNormalizeColumn` passes against this bug.** They inspect
# the returned frame, which is correct, and never ask about the input frame. The
# requirement "do not modify the caller's data" was true in everyone's head and
# written down nowhere, so nothing enforced it. Same lesson as
# `test_returns_ndarray_not_list` in part 101, at a scale where it costs
# something: green means every claim that was written down is satisfied, and
# nothing more.

# %% [markdown]
# ### Step 1 — reproduce it as a test
#
# Written to fail against the current code. If it passes now, the diagnosis is
# wrong and the fix would be guesswork.

# %%
@pytest.mark.regression("in-place mutation of caller's frame")
class TestNoMutation:
    """Observed: after `normalize_column(df, "raw")`, the caller's own frame
    had been scaled in place — `[0.0, 5.0, 10.0]` came back as
    `[0.0, 0.5, 1.0]`. Cause: `df[col] = ...` writes into the argument, and
    returning `df` hides it behind an interface that looks pure.
    """

    def test_input_frame_is_not_modified(self, readings):
        before = readings["raw"].tolist()
        normalize_column(readings, "raw")
        assert readings["raw"].tolist() == before

    def test_returned_frame_is_a_different_object(self, readings):
        out = normalize_column(readings, "raw")
        assert out is not readings


# %%
ipytest.run("-k", "TestNoMutation")


# %% [markdown]
# Both red. `assert [0.0, 0.5, 1.0] == [0.0, 5.0, 10.0]` is the bug, stated as
# an executable claim.

# %% [markdown]
# ### Step 2 — the fix

# %%
def normalize_column(df, col):
    """Return a **new** frame with `col` min-max scaled.

    The input frame is not modified.

    Parameters
    ----------
    df : pd.DataFrame
    col : str
        Name of a numeric column.

    Returns
    -------
    pd.DataFrame
        A copy of df with `col` replaced by its scaled values.
    """
    logger.debug(f"normalize_column: col={col!r}, shape={df.shape}")
    out = df.copy()
    out[col] = normalize(df[col].to_numpy())
    return out


# %%
ipytest.run()


# %% [markdown]
# Everything green, including the two regression tests and the earlier ones that
# never noticed the problem.
#
# Note which artifact changed. The tests in `TestNormalizeColumn` were not
# wrong — they were **incomplete**, and the response was to add a claim rather
# than alter an existing one. That distinction matters when a bug arrives: the
# question is always whether the spec said the wrong thing or failed to say
# something, and the two answers lead to different edits.

# %% [markdown]
# ### How markers work
#
# `@pytest.mark.<name>(...)` attaches a label to a test or a class. pytest does
# nothing with it by default; it exists so runs can be filtered.
#
# 1. **Applying.** A marker on a class covers every method in it. Any arguments
#    are free-form and are for the human reading the code — pytest does not
#    interpret them.
# 2. **Selecting.** `-m` filters by marker expression, supporting `and`, `or`,
#    and `not`:
#
#    ```python
#    ipytest.run("-m", "regression")        # only regression tests
#    ipytest.run("-m", "not regression")    # everything else
#    ```
#
#    Note `-m` filters by **marker** while `-k` filters by **name**.
# 3. **Declaring.** Markers should be registered, in a real project under
#    `pyproject.toml`:
#
#    ```toml
#    [tool.pytest.ini_options]
#    markers = [
#        "regression(source): reproduces a failure observed in the wild",
#        "slow: takes more than a second",
#        "open_question(ref): pins current behavior on an undecided design point",
#    ]
#    addopts = "--strict-markers"
#    ```
#
# **Why declaring matters.** An unregistered marker only produces
# `PytestUnknownMarkWarning`. A typo like `@pytest.mark.regresion` therefore
# does nothing at all except quietly remove that test from every `-m regression`
# run. With `--strict-markers` an undeclared marker becomes a **collection
# ERROR** instead — the FAILED-versus-ERROR distinction from part 101 in
# practice. Nothing runs until the typo is fixed, which is correct for a mistake
# that would otherwise silently disable a filter.
#
# Two markers ship with pytest and do change behavior: `@pytest.mark.skip` /
# `skipif`, and `@pytest.mark.xfail` for a test expected to fail.
#
# The markers in this notebook are undeclared, so the run below warns. That
# warning is the demonstration.

# %%
ipytest.run("-m", "regression")


# %% [markdown]
# ## Pytest 106 — test doubles and mocking
#
# Scope: what to do when the code under test depends on something slow,
# nondeterministic, or external — a filesystem, a network call, a clock, a
# random source.
#
# The honest framing first: pure computation needs no mocks, and a great deal of
# code is pure computation. This part matters at the edges — I/O, config
# loading, anything talking to the world — and its most useful lesson is how
# often mocking can be avoided.

# %% [markdown]
# ### The vocabulary
#
# "Mock" is used loosely for a family of **test doubles**:
#
# - a **stub** returns canned data and is not inspected,
# - a **fake** is a real working implementation unsuitable for production — an
#   in-memory store standing in for a database,
# - a **mock** records how it was called, so the test can assert on the
#   interaction itself.
#
# The third is the dangerous one. Asserting that a function *was called with
# particular arguments* couples the test to the implementation's internal
# structure, so a refactor that changes nothing observable still breaks the
# test. Prefer asserting on the result.
#
# **The TDD relationship is uncomfortable and worth stating plainly.** TDD says
# to write the spec before the code. A mock encodes an assumption about *how*
# the code will be structured — which functions exist, what they are called,
# what they return. Written first, that is design pressure toward a testable
# seam, and genuinely useful. Written carelessly, it is a spec describing the
# implementation instead of the requirement, and it will pass while the system
# is broken. The rule that keeps it honest: mock the **boundary** — the thing
# outside the code — and never the code itself.

# %%
def load_readings(path):
    """Read a CSV of instrument readings. The boundary: touches the filesystem."""
    logger.debug(f"load_readings: {path}")
    return pd.read_csv(path)


def report(path, col):
    """Load readings from disk and return them with `col` scaled."""
    return normalize_column(load_readings(path), col)


# %% [markdown]
# ### Option 1 — do not mock. Use `tmp_path`.
#
# The first question is always whether the dependency can simply be used for
# real. For a filesystem it usually can.
#
# **How `tmp_path` works.** It is a fixture built into pytest, requested by name
# like any other. It supplies a fresh `pathlib.Path` to an empty directory,
# unique per test, created before the test and cleaned up afterwards. Nothing
# needs importing and nothing needs deleting. A sibling fixture, `tmp_path_factory`,
# is the session-scoped version for expensive shared setup.
#
# Using the real filesystem tests more than a mock would — real serialization,
# real parsing, real dtype inference on the way back in — and it cannot drift
# out of sync with the thing it stands for. This is the right default.

# %%
class TestReportWithRealFile:

    def test_csv_roundtrip(self, tmp_path, readings):
        path = tmp_path / "readings.csv"
        readings.to_csv(path, index=False)

        out = report(path, "raw")

        assert out["raw"].min() == 0.0
        assert out["raw"].max() == 1.0

    def test_missing_file_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            report(tmp_path / "absent.csv", "raw")


# %%
ipytest.run("-k", "TestReportWithRealFile")


# %% [markdown]
# ### Option 2 — `monkeypatch`
#
# When the dependency cannot be used for real — a paid API, a slow query, a
# clock — `monkeypatch` replaces something for the duration of one test.
#
# **How `monkeypatch` works.** It is another built-in fixture, requested by
# name. Its methods record the original value before changing anything, and
# pytest restores every change during teardown, whether the test passed, failed,
# or raised:
#
# ```python
# monkeypatch.setattr(obj, "name", replacement)   # replace an attribute
# monkeypatch.delattr(obj, "name")                # remove one
# monkeypatch.setitem(mapping, key, value)        # patch a dict entry
# monkeypatch.setenv("VAR", "value")              # patch an environment variable
# monkeypatch.chdir(path)                         # change working directory
# ```
#
# The automatic undo is the reason to prefer it over assigning to a module
# attribute by hand: a manual patch leaks if an assertion fails before the
# cleanup line, and a leaked patch is the order-dependence problem from part 103.
#
# **What to target.** Patch the name *where it is looked up*, not where it was
# defined. `report` calls `load_readings` as a global in its own module, so that
# module's attribute is the target. In a `.py` test module this is written as a
# dotted string, `monkeypatch.setattr("myproject.io.load_readings", fake)`. In a
# notebook the functions live in `__main__`, so that module object is passed
# directly — the same fact that lets `ipytest` collect tests from `__main__`.

# %%
import __main__


class TestReportWithMonkeypatch:

    def test_report_without_touching_disk(self, monkeypatch, readings):
        """The loader is replaced by a stub. No file is ever opened."""
        monkeypatch.setattr(__main__, "load_readings", lambda path: readings)

        out = report("nowhere/at/all.csv", "raw")

        assert out["raw"].max() == 1.0

    def test_loader_propagates_its_own_errors(self, monkeypatch):
        """A stub can also stand in for a failure that is awkward to provoke."""
        def exploding_loader(path):
            raise PermissionError("simulated permission denial")

        monkeypatch.setattr(__main__, "load_readings", exploding_loader)

        with pytest.raises(PermissionError):
            report("locked.csv", "raw")

    def test_patch_is_undone_afterwards(self):
        """Runs after the two above. If monkeypatch leaked, this fails."""
        assert load_readings.__name__ == "load_readings"


# %%
ipytest.run("-k", "TestReportWithMonkeypatch")


# %% [markdown]
# `test_loader_propagates_its_own_errors` is the case that justifies the whole
# technique. Provoking a real permission error inside a test is awkward and
# platform-dependent; a stub that raises one is three lines. Faking an **error**
# path is generally a better use of a double than faking a success path, since
# success paths can usually be exercised for real.
#
# `test_patch_is_undone_afterwards` is a test about the test framework, which is
# normally a smell. It is here once, deliberately, because "the patch is
# reverted" is the property the whole approach rests on, and it is worth seeing
# demonstrated rather than asserted in prose.

# %% [markdown]
# ### Option 3 — injection, which removes the need
#
# Both options above reach for a global. The alternative is to make the
# dependency a **parameter**, so a test supplies a different one by calling the
# function differently. No patching, no framework, nothing to leak.
#
# This is the design-pressure argument for TDD in its purest form. The awkward
# part of testing `report` was that it reaches out to a hard-coded global; that
# awkwardness was information about the design, and fixing it improves the
# function for non-test callers too — anyone loading from a database or an
# in-memory frame can now do so.
#
# The trade is a slightly wider signature. In a library that is usually worth
# it; at an application's outermost layer it often is not.

# %%
def report_injected(path, col, loader=load_readings):
    """As `report`, but the loader is a parameter with a sensible default."""
    return normalize_column(loader(path), col)


class TestReportInjected:

    def test_uses_the_supplied_loader(self, readings):
        out = report_injected("ignored.csv", "raw", loader=lambda p: readings)
        assert out["raw"].max() == 1.0

    def test_default_loader_still_reads_disk(self, tmp_path, readings):
        path = tmp_path / "r.csv"
        readings.to_csv(path, index=False)
        assert report_injected(path, "raw")["raw"].max() == 1.0


# %%
ipytest.run("-k", "TestReportInjected")


# %% [markdown]
# ### How `unittest.mock.MagicMock` works
#
# From the standard library, not pytest. A `MagicMock` is an object that
# accepts **any** attribute access or call and returns another `MagicMock`,
# while recording everything that happened to it:
#
# ```python
# fake = MagicMock(return_value=some_value)
# fake("arg")                      # returns some_value, records the call
# fake.assert_called_once_with("arg")
# fake.call_count                  # 1
# fake.call_args                   # the arguments of the last call
# ```
#
# It is the right tool when the **call itself** is the requirement — "the audit
# log must be written exactly once," "the payment API must not be hit twice."
#
# It is the wrong tool when the result is what matters, and the failure mode is
# specific: because a `MagicMock` answers every attribute and call with another
# `MagicMock`, a test can pass while the code does something meaningless with
# the result. Nothing ever raises `AttributeError`, so typos and wrong
# assumptions go undetected. Preferring `monkeypatch` with a plain lambda, or
# injection, avoids that entirely.
#
# The example below asserts on an interaction that genuinely is the requirement:
# the file is read once, not once per column.

# %%
from unittest.mock import MagicMock


class TestLoaderCalledOnce:

    def test_loader_invoked_exactly_once(self, readings):
        fake_loader = MagicMock(return_value=readings)

        report_injected("sensor.csv", "raw", loader=fake_loader)

        fake_loader.assert_called_once_with("sensor.csv")


# %%
ipytest.run("-k", "TestLoaderCalledOnce")


# %% [markdown]
# ### Summary: the order to try things in
#
# 1. **Use the real thing** — `tmp_path`, a real array, a real DataFrame. Most
#    dependencies are cheap enough.
# 2. **Inject it** — make it a parameter. Improves the design, needs no
#    framework.
# 3. **`monkeypatch`** — for globals that cannot reasonably be injected, and for
#    error paths that are hard to provoke.
# 4. **`MagicMock`** — only when the interaction itself is the requirement.
#
# Reaching for 4 first produces tests that break on every refactor. "Hard to
# test without mocks" is usually a statement about coupling rather than about
# testing.

# %%
ipytest.run()


# %% [markdown]
# ## Pytest 107 — auditing a suite you did not write
#
# Scope: how to find out whether a green suite means anything. This applies to
# any inherited codebase — code written by someone who has left, code generated
# by a tool, or one's own code from long enough ago.
#
# Everything here uses concepts from 101–106 and introduces no new pytest
# features. The techniques are questions, not APIs.

# %% [markdown]
# ### The problem
#
# A passing suite is worth exactly as much as the confidence that it would
# **fail** if the code were wrong. The tests must be *sensitive* to the behavior
# they claim to check, and that property is not visible by reading them.
# `assert result is not None` reads like a test and detects nothing.
#
# Three audits, in increasing cost.

# %% [markdown]
# ### Audit 1 — mutation: break the code, expect red
#
# The direct method. Introduce a deliberate defect and confirm something goes
# red. If the suite stays green, the behavior that was broken is untested,
# regardless of how many tests exercise that function.
#
# This is the "watch it fail first" instinct from part 101, applied backwards in
# time to tests that already exist — which is exactly the situation with
# inherited code, where the red step was never observed. Formal tooling exists
# (`mutmut`, `cosmic-ray`), but doing it by hand on the functions that matter is
# where the insight is.

# %%
_good_normalize = normalize          # keep the correct one to restore


def normalize(x):                     # noqa: F811  — deliberate defect
    """MUTANT: drops the min-subtraction. Scales by range but does not shift."""
    if not isinstance(x, np.ndarray):
        raise TypeError(f"x must be a numpy ndarray, got {type(x).__name__}")
    if not np.issubdtype(x.dtype, np.number):
        raise TypeError(f"x must have a numeric dtype, got {x.dtype}")
    if x.ndim != 1:
        raise ValueError(f"x must be 1-D, got {x.ndim}-D")
    if x.size == 0:
        raise ValueError("x must not be empty")
    if not np.isfinite(x).all():
        raise ValueError("x must be finite")
    min_val, max_val = x.min(), x.max()
    scale = max_val - min_val
    if scale == 0:
        raise ValueError(f"x is constant (every element is {min_val})")
    return x / scale                  # the defect: no `- min_val`


# %%
ipytest.run()


# %% [markdown]
# Red in several places — so the min-subtraction is genuinely covered. That is a
# positive result: the suite detected a defect it was never explicitly told
# about.
#
# Read the **pattern** of failures, not just the count.
# `test_endpoints_are_exact` catches it; `test_ordering_is_preserved` does not,
# because the mutant is still monotonic and the structural invariant is blind to
# it. Neither test is wrong. Each test detects a specific class of defect, and
# coverage of a *line* is not coverage of its *behavior* — which is the main
# thing a coverage percentage fails to tell you.
#
# Try a second mutant before restoring: change `scale == 0` to `scale < 0`,
# which can never be true. Which tests notice, and which corner case silently
# stops being checked?

# %%
normalize = _good_normalize
ipytest.run()


# %% [markdown]
# ### Audit 2 — order dependence
#
# From part 103: shared state plus mutation equals order-dependent tests. The
# check is to run the suite in a different order and see whether the result
# changes.
#
# ```
# pytest --ff                    # failures first: a different order
# pytest tests/test_one.py       # one file alone
# pytest -k "not TestFoo"        # with a group removed
# pytest -p no:randomly          # disable randomisation, if pytest-randomly is installed
# ```
#
# The strongest version runs each test file **in its own process** and compares
# against the full-suite result. A test that passes alone and fails in company —
# or the reverse — is depending on something another test did.
#
# What to look for as the cause: fixtures with a scope wider than `function`
# that hand out mutable objects, module-level caches, registries that tests
# write into, and global configuration. None of these are necessarily bugs. All
# are worth measuring rather than assuming.

# %% [markdown]
# ### Audit 3 — read for weak assertions
#
# The cheapest audit, and the one that found the most in this notebook. Search
# for claims that almost anything satisfies:
#
# - `assert x is not None` — satisfied by every non-`None` value. Usually the
#   real claim is "this expression does not raise," which is better written as a
#   bare call with a docstring saying so.
# - `assert isinstance(x, SomeType)` alone — constrains the container, says
#   nothing about contents. This is `test_returns_ndarray_not_list` from part
#   101, which passed against an implementation two other tests rejected.
# - `pytest.raises(SomeError)` with no `match=` where several conditions raise
#   that class — passes for the wrong reason. Part 104 showed `match=` closing
#   this.
# - `pytest.approx` with a tolerance wide enough to admit anything — the numeric
#   version of the same weakness.
# - A test that passes because a **library** raised, not because the code under
#   test checked — `test_empty_array_raises` in part 102, which relies on numpy.
# - A test whose assertions never ran, because an early `return` or a
#   conditional skipped them.
#
# One more, specific to generated or copied code: **assertions that restate the
# implementation.** If a test computes the expected value the same way the code
# does, it verifies nothing but self-consistency. Independently stated expected
# values, or a separate reference implementation to compare against, are the
# defense.

# %% [markdown]
# ### Where this leaves the loop
#
# The full cycle, with every part of this notebook in its place:
#
# | Source of the requirement | Part | Artifact |
# |---|---|---|
# | Designed up front | 101 | spec written before the code |
# | Anticipated failure | 102 | corner cases and the input contract |
# | Repeated structure | 103 | fixtures and a parametrized table |
# | Unknown exact values | 103 | invariants and `approx` |
# | A seam between components | 104 | integration spec, `match=` on errors |
# | Observed in the wild | 105 | reproduce, fix, mark with provenance |
# | An awkward dependency | 106 | inject first, patch second, mock last |
# | Doubt about the suite itself | 107 | mutate, reorder, read for weak claims |
#
# The through-line: a test is a **written-down requirement**, and its value is
# entirely determined by whether it would notice that requirement being
# violated. TDD is the discipline of writing the requirement first, so the
# noticing is proven before the code exists. Everything after part 101 is the
# same idea applied to requirements discovered by other means.
#
# For an inherited suite, part 107 is the entry point. Mutating the
# implementation and watching what turns red is how a suite becomes
# trustworthy — and every place where nothing turns red is a requirement nobody
# has written down yet.

# %%
ipytest.run()

# %% [markdown]
# ## Pytest 207 — intercepting a resource-backed dependency
#
# Scope: the mocking case part 106 deferred — a dependency that holds a
# **resource**. It has to be opened, is talked to through a protocol, and has to
# be closed. A connection, a session, a handle.
#
# This sits after 107 because it needs everything before it: fixtures and their
# scope from 103, `match=` from 104, and `monkeypatch` from 106. It is the first
# part of a second series, so the numbering restarts.
#
# The word "intercept" is the right instinct, and it is worth making precise,
# because it is not what it sounds like. Nothing sits *between* the code and the
# dependency watching traffic go past. What actually happens is that the **name
# the caller looks up is rebound to something else**, so the call never reaches
# the real thing at all. The code is unchanged and unaware; it asks for
# `SensorLink`, and during the test that name refers to a different class.

# %%
class SensorLink:
    """A resource-backed source of readings.

    Stands in for any driver with an open / talk / close lifecycle. Calling it
    here fails, which is the point: the tests below must run with nothing
    attached.
    """

    def __init__(self, address):
        self.address = address

    def open(self):
        raise RuntimeError(f"no source available at {self.address}")

    def query(self, command):
        raise RuntimeError("link is not open")

    def close(self):
        pass


def acquire(address, count):
    """Open a link, read `count` values, close it, return them normalized."""
    link = SensorLink(address)
    link.open()
    try:
        raw = [float(link.query("READ?")) for _ in range(count)]
    finally:
        link.close()
    return normalize(np.array(raw))


# %% [markdown]
# ### Why a lambda is not enough here
#
# A single-call dependency can be replaced with `lambda path: readings`. A
# resource cannot, because the code does four different things to it — it
# constructs, opens, queries repeatedly, and closes. The replacement has to
# support all four.
#
# So the double is a **class with the same surface**: a *fake* in the vocabulary
# from part 106. It is a real working implementation that happens to be
# unsuitable for production. Writing one by hand rather than reaching for
# `MagicMock` buys two things.
#
# It **enforces the interface**. A `MagicMock` answers every call with another
# `MagicMock`, so `link.quiery("READ?")` — misspelled — succeeds silently and
# the test passes while the code is wrong. The fake below raises
# `AttributeError`, as the real one would.
#
# It **models the state machine**. The real thing cannot be queried before it is
# opened. The fake enforces that too, so a test catches a lifecycle mistake
# instead of quietly tolerating it.
#
# The fake also records what it was asked to do, which is what makes the
# protocol itself testable.

# %%
class FakeSensorLink:
    """Same surface as SensorLink. No resource, and it remembers everything."""

    def __init__(self, address, responses=None):
        self.address = address
        self.responses = list(responses if responses is not None else [1.0, 2.0, 3.0])
        self.commands = []          # every command received, in order
        self.is_open = False
        self.close_count = 0        # so a test can assert cleanup happened

    def open(self):
        self.is_open = True

    def query(self, command):
        if not self.is_open:
            raise RuntimeError("query before open")   # the real one fails too
        self.commands.append(command)
        return self.responses.pop(0)

    def close(self):
        self.is_open = False
        self.close_count += 1


# %% [markdown]
# ### Getting hold of the instance the code built
#
# One wrinkle: `acquire` constructs its own link. The test never sees that
# object, so it cannot inspect what was recorded.
#
# The fix is to patch in a **factory** that keeps a reference to everything it
# builds. The fixture below returns a callable that stands in for the class —
# calling it produces a fake — and exposes the list of instances created, so
# assertions can be made after the fact.
#
# This is a general pattern any time the code under test constructs its own
# collaborator: replace the constructor, not the instance.

# %%
@pytest.fixture
def fake_link_factory():
    """Stands in for the SensorLink class. Records every link it creates."""
    made = []

    def factory(address, responses=None):
        link = FakeSensorLink(address, responses)
        made.append(link)
        return link

    factory.made = made
    return factory


# %% [markdown]
# ### The tests
#
# Note what becomes checkable once the resource is faked. The first test is
# about the result, as usual. The next three are about the **protocol** — the
# sequence of interactions — and this is the case where mock-style assertions on
# calls are legitimate rather than over-coupling: with a resource, the
# interaction *is* the requirement. Failing to close a link is a real defect
# that no assertion about the returned array can detect.
#
# **A notebook-specific caution.** The patch target below is `__main__`, because
# that is the module notebook cells live in. In a real test *file* this must be
# the module under test —
# `monkeypatch.setattr("myproject.acquisition.SensorLink", ...)` — because
# inside a file run under pytest, `import __main__` resolves to *pytest's*
# `__main__`, not yours, and the patch fails with `AttributeError`.

# %%
import __main__


class TestAcquireWithFakeLink:
    """No resource is touched. The real SensorLink would raise on open()."""

    def test_returns_normalized_readings(self, monkeypatch, fake_link_factory):
        monkeypatch.setattr(__main__, "SensorLink", fake_link_factory)

        out = acquire("source-1", 3)

        assert out.min() == 0.0
        assert out.max() == 1.0

    def test_sends_the_expected_commands(self, monkeypatch, fake_link_factory):
        """The protocol is the requirement: one READ? per requested value."""
        monkeypatch.setattr(__main__, "SensorLink", fake_link_factory)

        acquire("source-1", 3)

        link = fake_link_factory.made[0]
        assert link.commands == ["READ?", "READ?", "READ?"]

    def test_closes_the_link(self, monkeypatch, fake_link_factory):
        monkeypatch.setattr(__main__, "SensorLink", fake_link_factory)

        acquire("source-1", 3)

        assert fake_link_factory.made[0].close_count == 1

    def test_closes_the_link_even_when_the_body_raises(self, monkeypatch,
                                                       fake_link_factory):
        """Constant readings make normalize raise. The link must still close —
        this is what the `finally` in acquire is for, and without this test
        nothing would notice if someone removed it."""
        monkeypatch.setattr(
            __main__, "SensorLink",
            lambda addr, responses=None: fake_link_factory(addr, [5.0, 5.0, 5.0]),
        )

        with pytest.raises(ValueError, match="constant"):
            acquire("source-1", 3)

        assert fake_link_factory.made[0].close_count == 1

    def test_without_the_patch_there_is_no_source(self):
        """Proof that the other tests were not quietly reaching a real one."""
        with pytest.raises(RuntimeError, match="no source available"):
            acquire("source-1", 3)


# %%
ipytest.run("-k", "TestAcquireWithFakeLink")


# %% [markdown]
# `test_closes_the_link_even_when_the_body_raises` is the one that justifies the
# whole apparatus. The `finally` in `acquire` is exactly the kind of line that
# gets deleted during a refactor by someone who cannot see why it is there, and
# no test of the returned value would catch it. Leaked resources are among the
# most expensive bugs to find in the field and among the cheapest to test for
# with a fake.
#
# `test_without_the_patch_there_is_no_source` is worth adopting as a habit. It
# proves the other tests are genuinely running against the double. Without it, a
# suite that silently found a real resource — a leftover session, a default that
# happens to work on one machine — would look identical.

# %% [markdown]
# ### The drift problem, and what to do about it
#
# Every fake carries one risk: it can stop resembling the real thing. The real
# class gains a parameter, changes a return type, or renames a method, and the
# fake keeps happily returning what it always did. The suite stays green while
# the code is broken against the actual dependency. This is the single biggest
# argument against mocking, and it is a real one.
#
# Three defenses, in increasing strength.
#
# **Conformance tests.** Assert directly that the fake and the real class have
# the same surface. Cheap, catches renames and signature changes, and needs no
# resource — which is the whole point.
#
# **`autospec`.** `unittest.mock.create_autospec(SensorLink)` builds a double
# whose methods carry the real signatures, so a wrong call count or a misspelled
# method raises. It gives some of what a hand-written fake gives, without the
# state machine.
#
# **A contract test run against both.** The strongest option: one parametrized
# set of tests, run against the fake always and against the real thing only when
# it is available, guarded by `@pytest.mark.skipif`. Anything the two disagree
# about is exactly the drift. That is more machinery than this notebook needs,
# but it is what production code with an external dependency eventually grows.

# %%
LINK_INTERFACE = ["open", "query", "close"]


class TestFakeMatchesReal:
    """Cheap insurance that the double has not drifted from the original."""

    @pytest.mark.parametrize("name", LINK_INTERFACE)
    def test_method_exists_on_both(self, name):
        assert hasattr(SensorLink, name)
        assert hasattr(FakeSensorLink, name)

    @pytest.mark.parametrize("name", LINK_INTERFACE)
    def test_signatures_match(self, name):
        import inspect
        real = inspect.signature(getattr(SensorLink, name))
        fake = inspect.signature(getattr(FakeSensorLink, name))
        assert list(real.parameters) == list(fake.parameters)


# %%
ipytest.run("-k", "TestFakeMatchesReal")


# %% [markdown]
# ### Owning the seam
#
# One design point, because it decides how much of this is ever needed.
#
# `acquire` above talks to `SensorLink` directly, so the seam is at the driver
# boundary. The alternative is to write a thin adapter of one's own — a small
# class that wraps the third-party driver and exposes only the two or three
# operations actually used — and have everything else talk to *that*.
#
# The adapter costs a file. It buys three things. The fake becomes small,
# because it only has to imitate the operations that are used rather than the
# driver's whole surface. Replacing the underlying library touches one file
# instead of every call site. And the conformance test has a small, stable
# interface to check rather than a large third-party one.
#
# The general rule this is an instance of: **mock what you own, one step in from
# what you do not.** Doubling a third-party API directly means the fake has to
# track someone else's release notes forever.

# %%
ipytest.run()


# %% [markdown]
# ## Appendix A — cheat sheet
#
# Everything used in this notebook, in one place.

# %% [markdown]
# ### Writing tests
#
# | What | How |
# |---|---|
# | A test | `def test_thing():` — passes if it returns, fails if anything raises |
# | A group | `class TestThing:` — namespace only; must not define `__init__` |
# | Expect an exception | `with pytest.raises(ValueError):` |
# | ...and check the message | `with pytest.raises(ValueError, match="constant"):` (regex, uses `re.search`) |
# | ...and inspect it | `with pytest.raises(ValueError) as exc:` then `str(exc.value)` |
# | Any of several | `pytest.raises((TypeError, ValueError))` |
# | Expect a warning | `with pytest.warns(UserWarning):` |
# | Compare floats | `assert got == pytest.approx(want)` |
# | ...near zero | `pytest.approx(0.0, abs=1e-9)` — the default `abs` is `1e-12` |
# | ...with a relative tolerance | `pytest.approx(want, rel=1e-3)` |
# | Fail deliberately | `pytest.fail("reason")` |
# | Skip at runtime | `pytest.skip("reason")` |
# | Skip if a library is absent | `np = pytest.importorskip("numpy")` at module level |
#
# `approx` works elementwise on arrays, lists, and dicts, and belongs on the
# right of the `==`.

# %% [markdown]
# ### Fixtures
#
# | What | How |
# |---|---|
# | Define | `@pytest.fixture` above a function |
# | Use | name it as a test parameter — matching is by **name** |
# | Chain | a fixture takes other fixtures as parameters |
# | Scope | `@pytest.fixture(scope="function" \| "class" \| "module" \| "session")` |
# | Teardown | `yield` the value instead of returning; code after `yield` runs after |
# | Apply without naming | `@pytest.fixture(autouse=True)` — use sparingly |
# | Fetch by string | `request.getfixturevalue("name")` |
# | Share across files | put it in `conftest.py` |
#
# Built-in fixtures used here: `tmp_path` (fresh directory per test),
# `monkeypatch` (auto-reverting patches), `request` (introspection),
# `capsys` (captured stdout/stderr).
#
# Default scope is `function`, rebuilt per test. Wider scopes share one object —
# safe only if nothing mutates it.

# %% [markdown]
# ### Parametrize and markers
#
# | What | How |
# |---|---|
# | Table of cases | `@pytest.mark.parametrize("a,b", [(1, 2), (3, 4)])` |
# | Readable names | add `ids=["first", "second"]` |
# | Cartesian product | stack two `parametrize` decorators |
# | Whole class | put the decorator on the class |
# | Custom label | `@pytest.mark.regression("...")` |
# | Skip | `@pytest.mark.skip(reason="...")` |
# | Conditional skip | `@pytest.mark.skipif(sys.platform == "win32", reason="...")` |
# | Known failure | `@pytest.mark.xfail(reason="...")` |
#
# Declare custom markers in `pyproject.toml` or they only warn:
#
# ```toml
# [tool.pytest.ini_options]
# markers = ["regression(source): reproduces a failure seen in the wild"]
# addopts = "--strict-markers"
# ```

# %% [markdown]
# ### Running
#
# In a notebook, every argument to `ipytest.run(...)` passes straight through to
# pytest, so the two columns are the same flags.
#
# | Goal | Notebook | Terminal |
# |---|---|---|
# | Everything defined | `ipytest.run()` | `pytest` |
# | By name | `ipytest.run("-k", "Noisy")` | `pytest -k Noisy` |
# | By marker | `ipytest.run("-m", "regression")` | `pytest -m regression` |
# | Verbose | `ipytest.run("-v")` | `pytest -v` |
# | Show print/log output | `ipytest.run("-s")` | `pytest -s` |
# | Stop at first failure | `ipytest.run("-x")` | `pytest -x` |
# | Last failures first | `ipytest.run("--ff")` | `pytest --ff` |
# | Only what failed last | — | `pytest --lf` |
# | One test | `ipytest.run("-k", "test_exact")` | `pytest path::Class::test_exact` |
# | Full assert output | `ipytest.run("-vv")` | `pytest -vv` |
# | Local variables on failure | `ipytest.run("-l")` | `pytest -l` |
#
# `-k` filters by **name**, `-m` filters by **marker**. Both accept `and`, `or`,
# `not`.

# %% [markdown]
# ### ipytest specifics
#
# | What | How |
# |---|---|
# | Set up once | `ipytest.autoconfig()` — registers the magic, enables assert rewriting |
# | Define **and** run a cell's tests | `%%ipytest` as the literal first line |
# | Define only | a plain cell |
# | Run everything defined | `ipytest.run()` |
# | Remove a test | `del TestThing` |
# | Raise on failure | `ipytest.autoconfig(raise_on_error=True)` |
#
# `%%ipytest` **deletes every `[Tt]est*` name** before running, so a second
# magic cell wipes the first one's tests. Plain cells plus `ipytest.run()` let
# the suite accumulate.
#
# Node IDs show a temporary `t_<uuid>.py` file that ipytest writes into the
# working directory. Tests live in `__main__`, which is why
# `monkeypatch.setattr(__main__, ...)` is the notebook form — in a real test
# file, target the module under test by its dotted path instead.

# %% [markdown]
# ### Test doubles
#
# | Situation | Reach for |
# |---|---|
# | Needs a file or directory | `tmp_path` — use the real filesystem |
# | Dependency can be a parameter | injection: `def f(x, loader=default)` |
# | Global that cannot be injected | `monkeypatch.setattr(module, "name", replacement)` |
# | Environment variable | `monkeypatch.setenv("VAR", "value")` |
# | Dict entry | `monkeypatch.setitem(d, "k", v)` |
# | Working directory | `monkeypatch.chdir(path)` |
# | Resource with open/talk/close | a hand-written fake class |
# | Code that builds its own collaborator | patch the constructor with a recording factory |
# | The call itself is the requirement | `MagicMock` + `assert_called_once_with` |
# | Want real signatures enforced | `create_autospec(RealClass)` |
#
# Order of preference: use the real thing, inject it, patch it, mock it.

# %% [markdown]
# ### Project layout
#
# ```
# myproject/
#   pyproject.toml          # [tool.pytest.ini_options] lives here
#   src/myproject/
#   tests/
#     conftest.py           # fixtures shared by every test below this directory
#     test_core.py
#     test_integration.py
# ```
#
# ```toml
# [tool.pytest.ini_options]
# testpaths = ["tests"]
# addopts = "--strict-markers -q"
# markers = ["regression(source): reproduces a failure seen in the wild"]
# ```
#
# `conftest.py` is discovered automatically — never imported by hand. Fixtures
# defined there are visible to every test file beneath it.

# %% [markdown]
# ## Appendix B — retrofitting TDD onto code that already exists
#
# This notebook has shown TDD in its clean form: spec first, code second. Most
# real work does not start there. Code exists, it mostly works, and it was
# validated by running it and looking at the output.
#
# That validation was not worthless — it was real evidence, gathered by a person
# who knew what to look for. The problem is that it was **not written down**, so
# it cannot be repeated, and it evaporates the moment the session ends. Most of
# retrofitting is transcription rather than invention.

# %% [markdown]
# ### The ladder
#
# Informal checking and formal testing are the same activity at different levels
# of durability. The rungs, from least to most:
#
# 1. **Run it and look.** Print the output, eyeball it. Evidence exists only in
#    the moment.
# 2. **Assert in a scratch cell.** `assert result.max() == 1.0` right where the
#    experiment is. Now the check is explicit, but only runs when that cell is
#    re-run by hand.
# 3. **A test in the notebook.** Wrap it in `def test_...` and run it with
#    `ipytest`. Now it runs with everything else, and is reported.
# 4. **A test file.** Move it to `tests/test_thing.py`. Now it runs in CI,
#    without a human, forever.
#
# The gap people imagine between rungs 1 and 4 is much smaller than it looks.
# The useful move is to notice which rung a check is on and push it up one — not
# to leap from 1 to 4 across a whole codebase.

# %% [markdown]
# ### Rung 1 → 2: turn the look into an assertion
#
# The mechanical version of "I ran it and it looked right":
#
# ```python
# # before — evidence lives in the output, then disappears
# result = normalize(np.array([0.0, 5.0, 10.0]))
# print(result)          # [0.  0.5 1. ]  ← looks right
#
# # after — evidence lives in the code
# result = normalize(np.array([0.0, 5.0, 10.0]))
# assert result.max() == 1.0
# assert result[1] == pytest.approx(0.5)
# ```
#
# Nothing has been discovered here. The expected values were already known —
# they were the reason the printed output "looked right." Writing them down is
# the whole step.
#
# The one thing that requires care: **do not compute the expected value the way
# the code does.** If the check re-derives the answer with the same expression
# the implementation uses, it verifies only that the code agrees with itself.
# Write the number, or derive it a different way.

# %% [markdown]
# ### Rung 2 → 3: `if __name__ == "__main__"` blocks
#
# The script-shaped version of the same thing:
#
# ```python
# # thing.py
# def normalize(x):
#     ...
#
# if __name__ == "__main__":
#     print(normalize(np.array([0.0, 5.0, 10.0])))
#     print(normalize(np.array([1.0, 1.0, 1.0])))   # what does this do again?
# ```
#
# These rot for a specific reason: they are only exercised when someone runs the
# file directly, which stops happening once the module is imported by something
# else. They then quietly break and nobody notices, so their evidence value
# decays to zero while their line count stays.
#
# The conversion is nearly mechanical:
#
# ```python
# # tests/test_thing.py
# def test_scales_to_unit_range():
#     assert normalize(np.array([0.0, 5.0, 10.0])).max() == 1.0
#
# def test_constant_input_raises():
#     with pytest.raises(ValueError):
#         normalize(np.array([1.0, 1.0, 1.0]))
# ```
#
# One `print` becomes one `def test_`. The second case is the interesting one:
# the comment said the author did not remember what it did. Running it once and
# writing down what happened converts a question into a **characterization
# test** — see below.

# %% [markdown]
# ### Characterization tests: when the right answer is unknown
#
# Pure TDD assumes the correct behavior is known before the code is written.
# Retrofitting frequently violates that: the code does something, it has been in
# use, and whether the behavior is *correct* or merely *current* is genuinely
# unclear.
#
# A characterization test pins down what the code does today, without claiming
# it is right. It is not a compromise — it is the correct tool, because the
# thing that has to be prevented first is **accidental** change. Deliberate
# change comes later and is easy to spot: the test goes red and someone has to
# decide.
#
# ```python
# def test_negative_values_are_accepted():
#     """CHARACTERIZATION, not a requirement. Current behavior as of today:
#     negative inputs scale like any other. Whether that is intended for this
#     application has not been decided — see issue #12. If this test goes red,
#     the change was deliberate and this test should be updated with a note."""
#     out = normalize(np.array([-10.0, 0.0, 10.0]))
#     assert out[0] == 0.0
# ```
#
# Two habits keep these honest. Say in the docstring that it is a
# characterization test, so nobody mistakes it for a requirement. And mark them,
# so the undecided parts of the system can be listed:
# `@pytest.mark.open_question("issue-12")`.
#
# Over time each one gets promoted to a real requirement or deleted. The suite
# then records which decisions have actually been made — exactly the information
# that is otherwise lost.

# %% [markdown]
# ### Where to start when everything is untested
#
# Not at the top. Backfilling a whole codebase is a project that never finishes
# and produces low-value tests, because tests written far from any question tend
# to assert whatever the code already does.
#
# Four entry points, in order of return:
#
# **1. The next bug.** Never fix a bug without first writing a test that
# reproduces it. This is part 105 applied as policy, and it is the highest-value
# rule available: the test is cheap (the failure is already in hand), the red
# step proves the diagnosis, and the resulting suite grows exactly where the
# code has proven itself weakest.
#
# **2. The next change.** Before modifying a function, characterize what it
# currently does. Now the refactor has a safety net, and the net was built in
# five minutes rather than as a separate project.
#
# **3. New code only.** Everything written from now on gets TDD; existing code
# is characterized when touched. The tested fraction grows along the paths that
# are actually being worked on.
#
# **4. Whatever frightens you.** The function nobody wants to change is the one
# whose behavior is least understood. Characterizing it is how it becomes
# editable again.
#
# What all four have in common: the test is written at a moment when someone
# already has a specific question. Tests written without a question are the ones
# that end up asserting `is not None`.

# %% [markdown]
# ### Rung 3 → 4: notebook to test file
#
# Notebook tests are real tests, but they only run when someone opens the
# notebook. Moving them out is mostly mechanical:
#
# 1. **The code moves first.** Functions defined in cells become a module.
#    Nothing can be imported until it lives somewhere importable.
# 2. **Tests go to `tests/test_<thing>.py`**, with an import at the top:
#    `from myproject.thing import normalize`.
# 3. **Fixtures used by more than one file go to `tests/conftest.py`**, where
#    they are discovered automatically. No import.
# 4. **Patch targets change.** `monkeypatch.setattr(__main__, "SensorLink", ...)`
#    becomes `monkeypatch.setattr("myproject.acquisition.SensorLink", ...)`.
#    This is the one step that does not survive copy-paste — inside a file run
#    under pytest, `import __main__` resolves to *pytest's* `__main__` and the
#    patch fails with `AttributeError`.
# 5. **`ipytest.run()` calls disappear.** The runner is now the `pytest`
#    command.
# 6. **Markers get declared** in `pyproject.toml`, and `--strict-markers` turns
#    the warnings that were tolerable in a notebook into errors.
#
# What the notebook keeps is the part it is genuinely better at: exploration,
# the prose explaining *why* a requirement exists, and the red cells that show a
# test failing. A test file cannot show its own history; a notebook can.

# %% [markdown]
# ### The realistic end state
#
# Not 100% coverage, and not every module treated equally. What a retrofitted
# codebase looks like when it is working:
#
# - **Every fixed bug has a regression test** with its provenance recorded.
# - **The parts under active development are properly specified**, because they
#   were touched and characterized on the way past.
# - **The stable, boring parts have thin coverage**, and that is correct — they
#   are not changing, so tests there prevent nothing.
# - **The undecided behavior is marked**, so the open questions are a query
#   rather than folklore.
# - **New work is TDD from the start**, which is where the design pressure
#   actually pays.
#
# The measure is not how many tests exist. It is whether, when the code is
# wrong, something turns red — which is the question part 107 exists to answer,
# and the only one that matters.
