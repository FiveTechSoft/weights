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
