FUNCTION Main()
   LOCAL i, j, s := 0
   FOR i := 1 TO 5
      FOR j := 1 TO 5
         s += i * j
      NEXT
   NEXT
   ? s
RETURN NIL
