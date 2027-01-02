FUNCTION Main()
   LOCAL i, s := 0
   FOR i := 10 TO 1 STEP -3
      s += i
   NEXT
   ? s, i
RETURN NIL
