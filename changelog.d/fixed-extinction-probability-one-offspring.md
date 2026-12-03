`extinction_probability` returns 0 for an offspring law that is always exactly one, such as `Dirac(1)`, where it used to return 1. Each case infects exactly one other, so the outbreak never dies out.
