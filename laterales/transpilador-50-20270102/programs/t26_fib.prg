FUNCTION Main()
   ? Fib(12)
RETURN NIL
FUNCTION Fib(n)
   IF n < 2
      RETURN n
   ENDIF
RETURN Fib(n - 1) + Fib(n - 2)
