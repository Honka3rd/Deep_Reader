// Execution-only entry. Import test-guard-core.mjs for the side-effect-free API.
import { runGuard } from './test-guard-core.mjs';

process.exitCode = await runGuard(process.argv.slice(2));
