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
