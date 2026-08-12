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

# %%
import numpy as np
from attrs import NOTHING, define, field, fields

# %% [markdown]
# # Standard init
#
# `__init__` can be thought of as what raises and shapes the instance that already
# exists. It receives the object, configures it, and returns nothing -- returning
# anything but `None` is a `TypeError`. It has no say in *whether* the object
# exists or *which* object it is.


# %%
class PointInit:
    def __init__(self, x, y):
        print(f" __init__ got self={id(self)}, along with arg values: {x=}, {y=}")
        self.x = x
        self.y = y


# %%
p = PointInit(1, 2)

# %%
print(f"   p is at    {id(p)}  -> same object")
print(f"   p.x, p.y = {p.x}, {p.y}")

# %% [markdown]
# # New
#
# This is what happens at birth -- the snipping of the umbilical cord.
#
# `__new__` runs **first**, is implicitly a staticmethod, and receives the *class*
# rather than an instance. Its job is to decide which object comes back.
#
# Rule of thumb: always make the object via the default `__new__` inside your
# `__new__`, with `obj = super().__new__(cls)`. Skip it and you return `None`
# silently -- no object, no error.
#
# Two details that bite:
#
# * `super().__new__(cls)` -- **not** `super().__new__()`. It is a staticmethod, so
#   `cls` is explicit.
# * Do not pass extra args to `object.__new__`. `super().__new__(cls, x, y)` raises
#   unless the base actually consumes them (as `tuple` does).


# %%
class PointNewTraced(PointInit):
    """Bare minimum: show the handoff. __init__ is inherited unchanged."""

    def __new__(cls, *args, **kwargs):
        print(f" __new__   got cls={cls.__name__}, args={args}")
        obj = super().__new__(cls)
        print(f" __new__   allocated self={id(obj)}")
        return obj


# %%
p = PointNewTraced(1, 2)
print(f"   p is at {id(p)}  -> same id __new__ allocated")

# %% [markdown]
# Three things the ids show:
#
# 1. `__new__` ran first and never saw `self` -- there was no self to see.
# 2. Same id in both lines: one object, allocated by `__new__`, furnished by `__init__`.
# 3. **Both got `(1, 2)`.** Python hands the same arguments to both methods, which
#    is why `__new__` needs `*args, **kwargs` even when it ignores them.

# %% [markdown]
# ## The rule everything depends on
#
# When you write `Cls(...)`, Python does:
#
# ```python
# obj = Cls.__new__(Cls, *args, **kw)
# if isinstance(obj, Cls):          # <-- THE conditional
#     obj.__init__(*args, **kw)
# return obj
# ```
#
# If `__new__` returns something that is **not** an instance of the class,
# `__init__` is silently skipped and you get that other object back.


# %%
class PointHijack(PointInit):
    def __new__(cls, x, y):
        print(f" __new__   returning a plain tuple instead of a {cls.__name__}")
        return (x, y)


# %%
q = PointHijack(1, 2)
print("   result:", q, "| type:", type(q).__name__)
print("   note: no __init__ line printed -- it was never called")

# %% [markdown]
# ## Sub: keeping the object, widening the signature
#
# `__new__` consuming an argument does **not** remove it from what `__init__`
# receives. Both get the full original call. So if `__new__` accepts `w`/`u` but
# the inherited `__init__` is `(x, y)`, you get
# `TypeError: __init__() got an unexpected keyword argument 'w'`.
#
# Fix: override `__init__` with `*args, **kwargs` so it swallows everything, then
# decide inside whether to delegate. The `_from_new` flag is the handoff channel.


# %%
class PointNewSubedInit(PointInit):
    def __new__(cls, *args, **kwargs):
        obj = super().__new__(cls)
        obj._from_new = ("w" in kwargs or "u" in kwargs)
        print(f"{obj._from_new =}")
        if obj._from_new:
            obj.x = kwargs.get("w")
            obj.y = kwargs.get("u")
        return obj

    def __init__(self, *args, **kwargs):
        if self._from_new:
            print(" __init__ skipped, __new__ already set x/y")
            return
        # if w/u not called out explictly then take first two args as x,y in parents __init__
        super().__init__(*args[:2])


# %%
p = PointNewSubedInit(1, 2, 3.14, 6.28)
print("   ", type(p).__name__, "->", p.x, p.y, " <- extra positionals ignored")

# %%
p = PointNewSubedInit(1, 2, w=3.14, u=6.28)
print("   ", type(p).__name__, "->", p.x, p.y, " <- kwargs won, __init__ stood down")

# %% [markdown]
# Note `kwargs.pop` inside `__new__` would not help here: Python passes the
# **caller's** original kwargs to `__init__`, not your mutated local copy. There is
# no way to filter arguments on the way to the *automatic* `__init__` call.

# %% [markdown]
# ## Bypassing init
#
# The only real escape is to return a non-instance. Then `__init__` never fires
# automatically, and you call it yourself -- **with arguments you choose**. That
# manual call is the filtering that was impossible above.
#
# (The draft version of this cell called `obj.as_tuple()`, which was never defined.
# Building the tuple inline is what was meant.)


# %%
class PointNewBypassInit(PointInit):
    def __new__(cls, *args, **kwargs):
        w, u = kwargs.pop("w", None), kwargs.pop("u", None)
        obj = super().__new__(cls)
        if w is not None:
            obj.__init__(w, u)          # by hand, with args YOU choose
            return (obj.x, obj.y)       # not a PointNew -> auto-__init__ skipped
        return obj                      # normal path, __init__ runs on (1, 2)


# %%
p = PointNewBypassInit(3.14, 6.28)
print("   normal path:", type(p).__name__, "->", p.x, p.y)

# %%
q = PointNewBypassInit(1, 2, w=3.14, u=6.28)
print("   escape path:", q, "| type:", type(q).__name__)
print("   __init__ ran exactly once on each path -- by hand on the second")

# %% [markdown]
# **This is the pattern the framework runs on.** Two returns, two mechanisms:
#
# | return | is it a `cls`? | auto `__init__`? | you get back |
# |---|---|---|---|
# | `return obj` | yes | yes | a configured instance |
# | `return (obj.x, obj.y)` | no | no | a finished result |

# %% [markdown]
# # Interlude: `__call__`
#
# Unrelated to construction. It fires on `obj(...)`, not on `Cls(...)`. This is
# where an object's *life* happens -- `__init__` only filled out the paperwork.


# %%
class Multiplier:
    def __init__(self, k):
        self.k = k

    def __call__(self, x):
        return self.k * x


times3 = Multiplier(3)
print("   times3(7) ->", times3(7), "| callable?", callable(times3))

# %% [markdown]
# So the three roles are cleanly separated:
#
# | method | fires on | role |
# |---|---|---|
# | `__new__` | `Cls(...)` | decide: instance or result? |
# | `__init__` | `Cls(...)` | store construction params |
# | `__call__` | `obj(...)` | bind data, compute, store results |

# %% [markdown]
# # attrs, only the parts we need

# %% [markdown]
# ## `@define` writes the boilerplate
#
# **Gotcha:** it uses *auto_attribs*. Annotate one field and it switches to
# annotations-only mode, so an unannotated `x = field()` is ignored or errors.
# Every field needs a type annotation. Always.


# %%
@define
class Vec:
    x: float
    y: float = 0.0


print("   Vec(1, 2) ->", Vec(1, 2), "| equality:", Vec(1, 2) == Vec(1, 2))


# %% [markdown]
# ## `metadata` -- the hook the whole design hangs on
#
# An arbitrary dict attrs carries but never interprets. It survives onto the class,
# so we can later ask a class what its fields *mean*, not merely their type.


# %%
@define
class Tagged:
    a: int = field(default=1, metadata={"kind": "param"})
    b: int = field(default=2, metadata={"kind": "result"})


for f in fields(Tagged):
    print(f"   {f.name}: metadata={dict(f.metadata)}")
print("   query:", [f.name for f in fields(Tagged)
                    if f.metadata.get("kind") == "result"])


# %% [markdown]
# ## `init=False` -- a slot that is not a constructor argument


# %%
@define
class Later:
    a: int = field(default=1)
    b: int = field(init=False, default=None)


print("   Later(a=5) ->", Later(a=5))
try:
    Later(a=5, b=9)
except TypeError as e:
    print("   Later(a=5, b=9) ->", type(e).__name__, e)


# %% [markdown]
# ## `on_setattr` -- why plain assignment validates
#
# Easy to miss, and `__call__` depends on it. `@define` defaults to
# `on_setattr=[convert, validate]`, so converters run on **every** assignment.


# %%
@define
class Conv:
    x: float = field(converter=float, default=0.0)


c = Conv()
c.x = "3.5"
print("   after c.x = '3.5' ->", repr(c.x), type(c.x).__name__)
print("   with plain @attr.s it would still be the string")

# %% [markdown]
# Consequence: `__call__` can simply `setattr` the incoming data and get coercion
# and validation for free.

# %% [markdown]
# # Field kinds
#
# Thin wrappers over `field()` that stamp the `kind` tag.


# %%
def param(default=NOTHING, **kw):
    """Construction state."""
    return field(default=default, metadata={"kind": "param"}, **kw)


def call_field(**kw):
    """An argument to __call__, not to __init__."""
    return field(init=False, default=None, repr=False,
                 metadata={"kind": "call"}, **kw)


def result_field(**kw):
    """An output of __call__, retained on the instance."""
    return field(init=False, default=None, repr=False,
                 metadata={"kind": "result"}, **kw)


def stage_field(**kw):
    """Internal scratch."""
    return field(init=False, default=None, repr=False,
                 metadata={"kind": "stage"}, **kw)


def of_kind(cls, kind):
    """Field names tagged `kind`, in declaration order. Order matters later."""
    return [f.name for f in fields(cls) if f.metadata.get("kind") == kind]


# %% [markdown]
# ## A trap worth meeting now
#
# A call field carries `default=None` with `init=False`. attrs still **assigns that
# default** during `__init__`, and `on_setattr` fires the converter on it. So a
# naive `converter=float` explodes on `None` before you ever supply data.
#
# **Converters on call fields must tolerate `None`.**


# %%
def maybe_float(x):
    return None if x is None else float(x)


def array_converter(dtype=float):
    def convert(x):
        return None if x is None else np.asarray(x, dtype=dtype)
    return convert


# %% [markdown]
# # The Model base
#
# Three responsibilities: hold the views, implement `__call__`, implement `__new__`.


# %%
class Model:
    _quick = False

    # ---- views: subclasses override whichever apply ----
    def _compute(self, **call_args):
        raise NotImplementedError(f"{type(self).__name__} has no _compute")

    def _sympy(self):
        raise NotImplementedError(f"{type(self).__name__} has no symbolic view")

    def _plot(self, ax, **kw):
        raise NotImplementedError(f"{type(self).__name__} has no plot view")

    def sympy(self):
        return self._sympy()

    def plot(self, ax=None, **kw):
        if ax is None:
            import matplotlib.pyplot as plt
            _, ax = plt.subplots(figsize=(5, 3.2))
        self._plot(ax, **kw)
        return ax

    # ---- construction: instance or result? ----
    def __new__(cls, *args, **kw):
        obj = super().__new__(cls)
        names = of_kind(cls, "call")
        got = {}
        if cls._quick and args:                      # positional -> call fields
            if len(args) > len(names):
                raise TypeError(
                    f"{cls.__name__} takes at most {len(names)} positional "
                    f"argument(s) ({', '.join(names)}), got {len(args)}")
            got.update(zip(names, args))
            args = ()
        got.update({n: kw[n] for n in names if n in kw})
        if got:
            # exactly PointNewBypassInit: call __init__ by hand with FILTERED
            # kwargs, then return a non-instance so Python does not call it again
            obj.__init__(*args, **{k: v for k, v in kw.items() if k not in got})
            return obj(**got)
        return obj

    # ---- calling: bind, compute, store ----
    def __call__(self, *args, **kw):
        cls = type(self)
        names = of_kind(cls, "call")
        if len(args) > len(names):
            # zip() would silently DROP the extras -- __new__ checks this, so
            # __call__ must too, or the two entry points disagree
            raise TypeError(
                f"{cls.__name__} takes at most {len(names)} positional "
                f"argument(s) ({', '.join(names)}), got {len(args)}")
        bound = dict(zip(names, args))
        bound.update(kw)

        extra = set(bound) - set(names)
        if extra:
            raise TypeError(f"unexpected call arg(s): {sorted(extra)}")
        missing = [n for n in names if n not in bound]
        if missing:
            raise TypeError(f"missing call arg(s): {missing}")

        for n in names:
            setattr(self, n, bound[n])               # converters fire here

        out = self._compute(**{n: getattr(self, n) for n in names})

        results = of_kind(cls, "result")
        if results:
            vals = out if isinstance(out, tuple) else (out,)
            if len(vals) != len(results):
                raise ValueError(
                    f"{cls.__name__}._compute returned {len(vals)} value(s) "
                    f"but {len(results)} result field(s) declared")
            for n, v in zip(results, vals):
                setattr(self, n, v)
        return out


# %% [markdown]
# ## The decorator
#
# `@define` plus one flag. `kw_only=True` under `quick` is what frees the
# positional slots for data.


# %%
def model(maybe=None, quick=False, **kw):
    def wrap(cls):
        if quick:
            kw.setdefault("kw_only", True)
        cls = define(**kw)(cls)
        cls._quick = quick
        return cls
    return wrap(maybe) if maybe is not None else wrap


# %% [markdown]
# # Using it

# %% [markdown]
# ## One class, three uses


# %%
@model(quick=True)
class Scale(Model):
    """Multiply by a gain."""

    gain: float = param(default=2.0)
    x: np.ndarray = call_field(converter=array_converter())
    y: np.ndarray = result_field()

    def _compute(self, x):
        return self.gain * x

    def _sympy(self):
        import sympy as sp
        return sp.Symbol("g") * sp.Symbol("x")

    def _plot(self, ax, **kw):
        ax.plot(self.x, label="in")
        ax.plot(self.y, label="out")
        ax.legend(fontsize=7)
        return ax


# %%
print("   as a function :", Scale([1, 2, 3], gain=10))

s = Scale(gain=10)
print("   as an instance:", s)
print("   call it       :", s([1, 2, 3]))
print("   retained .x   :", s.x)
print("   retained .y   :", s.y)
print("   symbolic view :", s.sympy())

# %% [markdown]
# Trace it against `PointNewBypassInit`:
#
# * `Scale([1,2,3], gain=10)` -- data present, so `__new__` calls `__init__(gain=10)`
#   by hand (note `x` filtered out), then returns `obj(x=[1,2,3])`, an ndarray.
#   Not a `Scale`, so Python skips `__init__`. **Escape path.**
# * `Scale(gain=10)` -- no data, returns `obj`, a real `Scale`. Python runs
#   `__init__(gain=10)`. **Normal path.**


# %% [markdown]
# ## Multiple results
#
# `_compute` returns a tuple, unpacked into result fields in **declaration order**.
# Get the order wrong and values land in the wrong slots silently -- keep the return
# line next to the declarations.


# %%
@model(quick=True)
class Stats(Model):
    """Mean and spread."""

    x: np.ndarray = call_field(converter=array_converter())
    mean: float = result_field()
    std: float = result_field()

    def _compute(self, x):
        return float(x.mean()), float(x.std())


st = Stats()
print("   returns :", st([1, 2, 3, 4]))
print("   st.mean :", st.mean, "| st.std :", round(st.std, 4))


# %% [markdown]
# ## Guard rails


# %%
@model(quick=True)
class Broken(Model):
    """Declares two results, returns one."""

    x: np.ndarray = call_field()
    a: float = result_field()
    b: float = result_field()

    def _compute(self, x):
        return 1.0


for label, fn in [
    ("wrong result count ", lambda: Broken()([1])),
    ("missing call arg   ", lambda: Stats()()),
    ("unexpected kwarg   ", lambda: Stats()(x=[1], z=2)),
    ("too many positional", lambda: Stats()([1], [2])),
    ("too many, quick form", lambda: Stats([1], [2])),
]:
    try:
        fn()
    except Exception as e:
        print(f"   {label} -> {type(e).__name__}: {str(e)[:58]}")

# %% [markdown]
# That fourth case is a bug I found while writing this notebook, and it is present
# in the full framework too. `dict(zip(names, args))` silently **drops** extra
# positionals, so `Stats()([1], [2])` happily returned `(1.0, 0.0)`.
#
# `__new__` had the length check; `__call__` did not. Two entry points to the same
# binding logic, and only one validated. Worth adding to `mvmodel.py`.


# %% [markdown]
# ## Mixins and the MRO trap
#
# Shared behaviour goes in a mixin. It **must** precede `Model` in the bases, or
# `Model._compute` (which raises) wins the method lookup.


# %%
class Doubler:
    def _compute(self, x):
        return 2 * np.asarray(x)


@model(quick=True)
class Right(Doubler, Model):
    x: np.ndarray = call_field()
    y: np.ndarray = result_field()


@model(quick=True)
class Wrong(Model, Doubler):
    x: np.ndarray = call_field()
    y: np.ndarray = result_field()


print("   Right MRO:", " -> ".join(c.__name__ for c in Right.__mro__[:4]))
print("   Right([1,2]) ->", Right([1, 2]))
print("   Wrong MRO:", " -> ".join(c.__name__ for c in Wrong.__mro__[:4]))
try:
    Wrong([1, 2])
except NotImplementedError as e:
    print("   Wrong([1,2]) -> NotImplementedError:", e)


# %% [markdown]
# ## Introspection comes free
#
# Because kinds are recorded as metadata, a class can describe itself. This is what
# generated docs are built on.


# %%
def describe(cls):
    print(f"   {cls.__name__}: {(cls.__doc__ or '').strip()}")
    for kind in ("param", "call", "result"):
        names = of_kind(cls, kind)
        if names:
            print(f"     {kind:7s}: {', '.join(names)}")
    views = [n for n, a in (("sympy", "_sympy"), ("plot", "_plot"))
             if getattr(cls, a) is not getattr(Model, a)]
    print(f"     views  : {', '.join(views) or 'compute only'}")


for c in (Scale, Stats):
    describe(c)


def required(cls):
    """Mandatory params -- for validating a table of configurations."""
    return sorted(f.name for f in fields(cls)
                  if f.metadata.get("kind") == "param" and f.default is NOTHING)


# %% [markdown]
# ## Tolerant unpacking from a row
#
# attrs rejects unknown kwargs, so filter by declared names first. Missing
# mandatory params then still fail, which is what you want.


# %%
@model(quick=True)
class NeedsOne(Model):
    a: float = param()
    b: float = param(default=1.0)
    x: np.ndarray = call_field(converter=array_converter())
    y: np.ndarray = result_field()

    def _compute(self, x):
        return self.a * x


def from_mapping(cls, row, **override):
    row = dict(row)
    row.update(override)
    known = {f.name for f in fields(cls)}
    return cls(**{k: v for k, v in row.items() if k in known})


print("   required     :", required(NeedsOne))

row = {"a": 3.0, "b": 2.0, "vendor": "Acme", "lot": 7}
print("   extras dropped:", from_mapping(NeedsOne, row))

try:
    from_mapping(NeedsOne, {"b": 2.0, "vendor": "Acme"})
except TypeError as e:
    print("   missing manda.:", type(e).__name__, str(e)[:52])

print("   row with data :", from_mapping(NeedsOne, dict(row, x=[1.0, 2.0])),
      " <- quick form fired, this is the RESULT")

# %% [markdown]
# # Takeaways
#
# 1. `__new__` returning a non-instance skips `__init__`. That is the duality.
# 2. Both methods receive the **same** original arguments; `__new__` consuming one
#    does not hide it from `__init__`. Filtering is only possible on a manual call.
# 3. `metadata` is inert to attrs but queryable by you. That is the classification.
# 4. `init=False` gives a slot that is not a constructor argument.
# 5. `@define` runs converters on every `setattr`, so `__call__` validates free.
# 6. Converters on call fields must accept `None` -- the default is assigned too.
# 7. Mixins before `Model`; annotate every field.
#
# ## Not included here
#
# `array_param` with shape validators, optional call fields with `fallback`,
# `harvest_docs` (an AST walk pulling bare strings under fields into `__doc__`),
# and further views (`_diagram`, `_spice`). None change the shape -- they are more
# metadata kinds and more optional `_view` methods.
