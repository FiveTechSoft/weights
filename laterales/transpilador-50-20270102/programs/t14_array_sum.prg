FUNCTION Main()
   LOCAL a := {5, 10, 15, 20}, i, s := 0
   FOR i := 1 TO Len(a)
      s += a[i]
   NEXT
   ? s, Len(a), a[1], a[4]
RETURN NIL
