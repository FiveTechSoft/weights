FUNCTION Main()
   ? Fact(10)
RETURN NIL
FUNCTION Fact(n)
   IF n <= 1
      RETURN 1
   ENDIF
RETURN n * Fact(n - 1)
