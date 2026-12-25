"""A container class handed a lone string, bytes or another call's result is flagged.

pickle never writes collections.OrderedDict("...") and friends, whatever the string says. The strings here
are meaningless on purpose: the check must not depend on the text looking like code.
"""
import collections
import pickle
import unittest

from modelgate.scanner import scan_bytes


def kinds(data):
    return [f.kind for f in scan_bytes(data).findings]


ODICT = b"ccollections\nOrderedDict\n"
TEXT = b"X\x03\x00\x00\x00abc"
BYTES = b"C\x03abc"


class ArgumentType(unittest.TestCase):
    def flagged(self, data):
        rep = scan_bytes(data)
        self.assertIn("argument-type", [f.kind for f in rep.findings], data)
        self.assertEqual(rep.verdict, "suspicious", data)

    def test_string_bytes_and_call_results_are_flagged(self):
        self.flagged(b"\x80\x02" + ODICT + TEXT + b"\x85R.")
        self.flagged(b"\x80\x03" + ODICT + BYTES + b"\x85R.")
        self.flagged(b"\x80\x02" + ODICT + b"c_codecs\nencode\n" + TEXT + TEXT + b"\x86R\x85R.")

    def test_every_way_of_building_the_call(self):
        self.flagged(b"\x80\x02" + ODICT + b"(" + TEXT + b"tR.")                       # MARK ... TUPLE
        self.flagged(b"\x80\x02" + TEXT + b"q\x000" + ODICT + b"h\x00\x85R.")          # string from the memo
        self.flagged(b"\x80\x02" + ODICT + TEXT + b"\x85q\x010" + b"h\x01R.")          # tuple from the memo
        self.flagged(b"\x80\x02" + ODICT + TEXT + b"\x85\x81.")                         # NEWOBJ
        self.flagged(b"\x80\x04" + ODICT + TEXT + b"\x85}\x92.")                        # NEWOBJ_EX
        self.flagged(b"\x80\x02(" + ODICT + TEXT + b"o.")                               # OBJ
        self.flagged(b"(S'abc'\nicollections\nOrderedDict\n.")                          # INST
        self.flagged(b"\x80\x04\x8c\x0bcollections\x8c\x0bOrderedDict\x93" + TEXT + b"\x85R.")

    def test_other_containers(self):
        for module, name in (("collections", "deque"), ("collections", "Counter"), ("builtins", "set"),
                             ("builtins", "frozenset"), ("builtins", "list"), ("builtins", "dict"),
                             ("builtins", "tuple"), ("__builtin__", "set")):
            self.flagged(b"\x80\x02c" + f"{module}\n{name}\n".encode() + TEXT + b"\x85R.")

    def test_a_call_result_stays_one_after_build_or_appends(self):
        inner = b"c_codecs\nencode\n" + TEXT + TEXT + b"\x86R"
        self.flagged(b"\x80\x02" + ODICT + inner + b"Nb\x85R.")

    def test_what_pickle_really_writes_is_not_flagged(self):
        od = collections.OrderedDict(a=1, b=collections.OrderedDict(c=2))
        values = [od, {1, 2}, frozenset("ab"), collections.deque("abc"), collections.deque([1], maxlen=3),
                  collections.Counter("hello"), collections.defaultdict(list, a=[1]), ["abc"], ("abc",),
                  {"abc": b"abc"}, bytearray(b"abc")]
        for proto in range(pickle.HIGHEST_PROTOCOL + 1):
            for value in values:
                self.assertNotIn("argument-type", kinds(pickle.dumps(value, protocol=proto)), (proto, value))

    def test_damaged_stacks_do_not_crash(self):
        for data in (b"R.", b"\x80\x02\x85R.", ODICT + b"R.", b"\x80\x02o.", b"\x80\x02(o.", b"\x80\x02b.",
                     b"\x80\x02s.", b"\x80\x02(u.", b"\x80\x02\x92."):
            scan_bytes(data)


if __name__ == "__main__":
    unittest.main()
