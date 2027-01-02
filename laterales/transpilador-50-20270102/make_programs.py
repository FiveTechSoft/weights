#!/usr/bin/env python3
import os
here = os.path.dirname(os.path.abspath(__file__))
P = {}
def add(name, src): P[name] = src.strip() + "\n"

add("t01_arith", """
FUNCTION Main()
   LOCAL a := 17, b := 5
   ? a + b, a - b, a * b, a % b, -a
RETURN NIL
""")
add("t02_pow_int", """
FUNCTION Main()
   ? Int(7 / 2), Int(-7 / 2), Abs(-42), Min(3, 9), Max(3, 9)
RETURN NIL
""")
add("t03_for_sum", """
FUNCTION Main()
   LOCAL i, s := 0
   FOR i := 1 TO 100
      s += i
   NEXT
   ? s
RETURN NIL
""")
add("t04_for_step", """
FUNCTION Main()
   LOCAL i, s := 0
   FOR i := 10 TO 1 STEP -3
      s += i
   NEXT
   ? s, i
RETURN NIL
""")
add("t05_while", """
FUNCTION Main()
   LOCAL n := 1, c := 0
   DO WHILE n < 1000
      n *= 2
      c++
   ENDDO
   ? n, c
RETURN NIL
""")
add("t06_if_else", """
FUNCTION Main()
   LOCAL x := 42
   IF x > 100
      ? "grande"
   ELSEIF x > 10
      ? "mediano"
   ELSE
      ? "pequeno"
   ENDIF
RETURN NIL
""")
add("t07_case", """
FUNCTION Main()
   LOCAL d := 3
   DO CASE
   CASE d == 1
      ? "lunes"
   CASE d == 3
      ? "miercoles"
   OTHERWISE
      ? "otro"
   ENDCASE
RETURN NIL
""")
add("t08_strings", """
FUNCTION Main()
   LOCAL s := "Hola"
   ? Upper(s), Lower(s), Len(s), s + "!"
RETURN NIL
""")
add("t09_substr", """
FUNCTION Main()
   LOCAL s := "abcdefghij"
   ? SubStr(s, 3, 4), Left(s, 2), Right(s, 3), At("fg", s)
RETURN NIL
""")
add("t10_trim", """
FUNCTION Main()
   ? "[" + AllTrim("  x  ") + "]", "[" + Trim("x   ") + "]", "[" + LTrim("   x") + "]"
RETURN NIL
""")
add("t11_replicate", """
FUNCTION Main()
   ? Replicate("ab", 4), "[" + Space(3) + "]", Len(Space(5))
RETURN NIL
""")
add("t12_chr_asc", """
FUNCTION Main()
   ? Chr(65), Chr(97), Asc("Z"), Asc("a")
RETURN NIL
""")
add("t13_str_val", """
FUNCTION Main()
   ? Val("123") + 1, AllTrim(Str(456)), Val("3.5") * 2
RETURN NIL
""")
add("t14_array_sum", """
FUNCTION Main()
   LOCAL a := {5, 10, 15, 20}, i, s := 0
   FOR i := 1 TO Len(a)
      s += a[i]
   NEXT
   ? s, Len(a), a[1], a[4]
RETURN NIL
""")
add("t15_array_mod", """
FUNCTION Main()
   LOCAL a := {1, 2, 3}
   a[2] := 99
   ? a[1], a[2], a[3]
RETURN NIL
""")
add("t16_array_str", """
FUNCTION Main()
   LOCAL a := {"uno", "dos", "tres"}, i, s := ""
   FOR i := 1 TO Len(a)
      s += a[i] + ";"
   NEXT
   ? s
RETURN NIL
""")
add("t17_sort", """
FUNCTION Main()
   LOCAL a := {9, 3, 7, 1, 8}
   ASort(a)
   ? a[1], a[2], a[3], a[4], a[5]
RETURN NIL
""")
add("t18_hash", """
FUNCTION Main()
   LOCAL h := {"nombre" => "Ana", "edad" => 31}
   ? h["nombre"], h["edad"]
RETURN NIL
""")
add("t19_hash_mod", """
FUNCTION Main()
   LOCAL h := {"a" => 1}
   h["b"] := 2
   h["a"] := 10
   ? h["a"] + h["b"]
RETURN NIL
""")
add("t20_logic", """
FUNCTION Main()
   ? .T. .AND. .F., .T. .OR. .F., .NOT. .T., 3 > 2 .AND. 2 > 1
RETURN NIL
""")
add("t21_compare", """
FUNCTION Main()
   ? 5 == 5, 5 != 5, 5 <= 5, 5 >= 6, "abc" == "abc", "abc" = "ab"
RETURN NIL
""")
add("t22_contains", """
FUNCTION Main()
   ? "ell" $ "hello", "z" $ "hello"
RETURN NIL
""")
add("t23_iif", """
FUNCTION Main()
   LOCAL x := 7
   ? IIF(x % 2 == 0, "par", "impar"), IIF(x > 5, "mayor", "menor")
RETURN NIL
""")
add("t24_empty", """
FUNCTION Main()
   ? Empty(""), Empty("x"), Empty(0), Empty(5)
RETURN NIL
""")
add("t25_type", """
FUNCTION Main()
   ? ValType(1), ValType("s"), ValType(.T.), ValType({1})
RETURN NIL
""")
add("t26_fib", """
FUNCTION Main()
   ? Fib(12)
RETURN NIL
FUNCTION Fib(n)
   IF n < 2
      RETURN n
   ENDIF
RETURN Fib(n - 1) + Fib(n - 2)
""")
add("t27_fact", """
FUNCTION Main()
   ? Fact(10)
RETURN NIL
FUNCTION Fact(n)
   IF n <= 1
      RETURN 1
   ENDIF
RETURN n * Fact(n - 1)
""")
add("t28_gcd", """
FUNCTION Main()
   ? Gcd(48, 36), Gcd(17, 5)
RETURN NIL
FUNCTION Gcd(a, b)
   LOCAL t
   DO WHILE b != 0
      t := b
      b := a % b
      a := t
   ENDDO
RETURN a
""")
add("t29_static", """
FUNCTION Main()
   ? Counter(), Counter(), Counter()
RETURN NIL
FUNCTION Counter()
   STATIC n := 0
   n++
RETURN n
""")
add("t30_nested_for", """
FUNCTION Main()
   LOCAL i, j, s := 0
   FOR i := 1 TO 5
      FOR j := 1 TO 5
         s += i * j
      NEXT
   NEXT
   ? s
RETURN NIL
""")
add("t31_exit_loop", """
FUNCTION Main()
   LOCAL i, s := 0
   FOR i := 1 TO 20
      IF i % 2 == 0
         LOOP
      ENDIF
      IF i > 9
         EXIT
      ENDIF
      s += i
   NEXT
   ? s
RETURN NIL
""")
add("t32_primes", """
FUNCTION Main()
   LOCAL n, d, c := 0, ok
   FOR n := 2 TO 30
      ok := .T.
      FOR d := 2 TO n - 1
         IF n % d == 0
            ok := .F.
         ENDIF
      NEXT
      IF ok
         c++
      ENDIF
   NEXT
   ? c
RETURN NIL
""")
add("t33_reverse_str", """
FUNCTION Main()
   LOCAL s := "hola", r := "", i
   FOR i := Len(s) TO 1 STEP -1
      r += SubStr(s, i, 1)
   NEXT
   ? r
RETURN NIL
""")
add("t34_count_vowels", """
FUNCTION Main()
   LOCAL s := "murcielago", i, c := 0, ch
   FOR i := 1 TO Len(s)
      ch := SubStr(s, i, 1)
      IF ch $ "aeiou"
         c++
      ENDIF
   NEXT
   ? c
RETURN NIL
""")
add("t35_max_array", """
FUNCTION Main()
   LOCAL a := {4, 17, 9, 23, 6}, i, m := a[1]
   FOR i := 2 TO Len(a)
      IF a[i] > m
         m := a[i]
      ENDIF
   NEXT
   ? m
RETURN NIL
""")
add("t36_bubble", """
FUNCTION Main()
   LOCAL a := {5, 2, 8, 1}, i, j, t
   FOR i := 1 TO 3
      FOR j := 1 TO 4 - i
         IF a[j] > a[j + 1]
            t := a[j]
            a[j] := a[j + 1]
            a[j + 1] := t
         ENDIF
      NEXT
   NEXT
   ? a[1], a[2], a[3], a[4]
RETURN NIL
""")
add("t37_compound", """
FUNCTION Main()
   LOCAL x := 100
   x += 23
   x -= 3
   x *= 2
   ? x
RETURN NIL
""")
add("t38_inc_dec", """
FUNCTION Main()
   LOCAL x := 10
   x++
   x++
   x--
   ? x
RETURN NIL
""")
add("t39_string_cmp", """
FUNCTION Main()
   ? "apple" < "banana", "banana" < "apple", "abc" == "abd"
RETURN NIL
""")
add("t40_round", """
FUNCTION Main()
   ? Round(3.14159, 2), Round(2.5, 0), Round(123.456, 1)
RETURN NIL
""")
add("t41_invoice", """
FUNCTION Main()
   LOCAL qty := {2, 3, 1}, price := {10, 25, 40}, i, total := 0
   FOR i := 1 TO Len(qty)
      total += qty[i] * price[i]
   NEXT
   ? total, total * 21 / 100
RETURN NIL
""")
add("t42_collatz", """
FUNCTION Main()
   LOCAL n := 27, c := 0
   DO WHILE n != 1
      IF n % 2 == 0
         n := n / 2
      ELSE
         n := n * 3 + 1
      ENDIF
      c++
   ENDDO
   ? c
RETURN NIL
""")
add("t43_palindrome", """
FUNCTION Main()
   ? IsPal("radar"), IsPal("hola"), IsPal("ana")
RETURN NIL
FUNCTION IsPal(s)
   LOCAL i, n := Len(s)
   FOR i := 1 TO Int(n / 2)
      IF SubStr(s, i, 1) != SubStr(s, n - i + 1, 1)
         RETURN .F.
      ENDIF
   NEXT
RETURN .T.
""")
add("t44_power", """
FUNCTION Main()
   ? Pow2(2, 10), Pow2(3, 5), Pow2(5, 0)
RETURN NIL
FUNCTION Pow2(b, e)
   LOCAL r := 1, i
   FOR i := 1 TO e
      r *= b
   NEXT
RETURN r
""")
add("t45_multi_func", """
FUNCTION Main()
   ? Area(6, 7), Perim(6, 7)
RETURN NIL
FUNCTION Area(w, h)
RETURN w * h
FUNCTION Perim(w, h)
RETURN 2 * (w + h)
""")
add("t46_grades", """
FUNCTION Main()
   LOCAL g := {80, 95, 60, 75, 100}, i, s := 0, pass := 0
   FOR i := 1 TO Len(g)
      s += g[i]
      IF g[i] >= 70
         pass++
      ENDIF
   NEXT
   ? s / Len(g), pass
RETURN NIL
""")
add("t47_word_count", """
FUNCTION Main()
   LOCAL s := "uno dos tres cuatro", i, c := 1
   FOR i := 1 TO Len(s)
      IF SubStr(s, i, 1) == " "
         c++
      ENDIF
   NEXT
   ? c
RETURN NIL
""")
add("t48_hash_count", """
FUNCTION Main()
   LOCAL h := {"a" => 3, "b" => 4, "c" => 5}
   ? h["a"] + h["b"] + h["c"], Len(h)
RETURN NIL
""")
add("t49_procedure", """
FUNCTION Main()
   LOCAL x := 5
   ? Double(x), Triple(x)
RETURN NIL
FUNCTION Double(n)
RETURN n * 2
FUNCTION Triple(n)
RETURN n * 3
""")
add("t50_mixed", """
FUNCTION Main()
   LOCAL names := {"Ana", "Luis", "Eva"}, ages := {31, 25, 40}, i, best := 1
   FOR i := 2 TO Len(ages)
      IF ages[i] > ages[best]
         best := i
      ENDIF
   NEXT
   ? Upper(names[best]), ages[best], Len(names)
RETURN NIL
""")

assert len(P) == 50, len(P)
out = os.path.join(here, "programs")
os.makedirs(out, exist_ok=True)
for name, src in sorted(P.items()):
    open(os.path.join(out, name + ".prg"), "w").write(src)
print("wrote", len(P))
