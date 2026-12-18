# Experimental external SimLingo integration

This branch keeps SimLingo outside DriveSPLIT. Prepare it at the exact source
revision with:

```bash
python scripts/prepare_simlingo_external.py \
  --simlingo-root /kaggle/working/simlingo
```

The official checkpoint revision requested for Kaggle is
`RenzKa/simlingo@26c7c89e797d4e25bbf640013317af8da26a5454`; it is distinct from
the source revision `743b243afd6cf5ff51b9fa1f8cac86f22d569684`.

After the external encoder has produced projected visual tokens for each
sample, the SimLingo call site must invoke
`drivesplit.integration.simlingo_hooks.compact_image_placeholders`. This
removes unused `IMG_CONTEXT` slots and rebuilds the attention mask and
position IDs. It raises on too few placeholders and never truncates visual
features or pads them back to the dense budget.

The package is deliberately not a claim that external SimLingo inference has
run. The real-checkpoint runner fails closed until the external checkout,
checkpoint, and call-site hook are available.

