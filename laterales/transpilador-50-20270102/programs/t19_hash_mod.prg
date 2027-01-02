FUNCTION Main()
   LOCAL h := {"a" => 1}
   h["b"] := 2
   h["a"] := 10
   ? h["a"] + h["b"]
RETURN NIL
