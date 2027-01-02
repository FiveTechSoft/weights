FUNCTION Main()
   ? Pow2(2, 10), Pow2(3, 5), Pow2(5, 0)
RETURN NIL
FUNCTION Pow2(b, e)
   LOCAL r := 1, i
   FOR i := 1 TO e
      r *= b
   NEXT
RETURN r
