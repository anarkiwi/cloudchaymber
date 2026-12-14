//! Steps 6510 instructions under icicle-emu, from a SLEIGH module's `.ldefs`.
//!
//! `icicle-6510 LDEFS [LANGUAGE-ID]` reads requests from stdin and answers each step on stdout:
//!
//! - `M` and 65536 bytes: the memory every following step starts from.
//! - `S`, then A, X, Y, S, the status byte (`NV-BDIZC`), the PC (two bytes, little-endian), a
//!   count of patches (two bytes, little-endian) and that many patches (address, two bytes
//!   little-endian, then the byte): one instruction from that memory with the patches applied.
//!
//! Each step prints one line: the exit (`ok` when the instruction completed), the next PC, A, X,
//! Y, the 16-bit stack pointer, the flags N V B D I Z C, then `address=byte` for every byte the
//! instruction changed, all in hex. With `ICICLE_6510_PCODE` set, each step also writes the
//! P-Code icicle lifted for it to stderr.

use std::io::{self, BufRead, BufWriter, Write};
use std::path::Path;

use icicle_vm::cpu::lifter::{BlockLifter, InstructionLifter, Settings};
use icicle_vm::cpu::mem::{Mapping, perm};
use icicle_vm::cpu::{Arch, Cpu, arch::CallCov, arch::DataEncoding};
use icicle_vm::{Vm, VmExit};

const LANGUAGE: &str = "6510:LE:16:default";
const SPACE: usize = 0x10000;
const FLAGS: [&str; 7] = ["N", "V", "B", "D", "I", "Z", "C"];
const FLAG_BITS: [u8; 7] = [7, 6, 4, 3, 2, 1, 0];

struct Machine {
    vm: Vm,
    a: pcode::VarNode,
    x: pcode::VarNode,
    y: pcode::VarNode,
    sp: pcode::VarNode,
    flags: Vec<pcode::VarNode>,
    pcode: bool,
}

fn boot(cpu: &mut Cpu, entry: u64) {
    cpu.reset();
    cpu.write_pc(entry);
}

impl Machine {
    fn new(ldefs: &Path, language: &str) -> Result<Self, String> {
        let mut lang = sleigh_compile::SleighLanguageBuilder::new(ldefs, language)
            .build()
            .map_err(|e| format!("{}: {e}", ldefs.display()))?;
        let reg_next_pc = lang
            .sleigh
            .add_custom_reg("NEXT_PC", 8)
            .ok_or("cannot add NEXT_PC")?;
        let reg = |name: &str| {
            lang.sleigh
                .get_varnode(name)
                .ok_or(format!("no register {name}"))
        };
        let (a, x, y, sp) = (reg("A")?, reg("X")?, reg("Y")?, reg("SP")?);
        let flags = FLAGS
            .iter()
            .map(|f| reg(f))
            .collect::<Result<Vec<_>, _>>()?;
        let triple = target_lexicon::Triple::unknown();
        let arch = Arch {
            encoding: DataEncoding::from_triple_with_fallback(&triple),
            triple,
            reg_pc: lang.pc,
            reg_next_pc,
            reg_sp: sp,
            reg_isa_mode: None,
            isa_mode_context: vec![lang.initial_ctx],
            reg_init: vec![],
            temporaries: vec![],
            call_cov: CallCov::default(),
            on_boot: boot,
            sleigh: lang.sleigh,
        };
        let lifter = BlockLifter::new(Settings::default(), InstructionLifter::new());
        let mut vm = Vm::new(Cpu::new_boxed(arch), lifter);
        vm.enable_jit = false;
        Ok(Self {
            vm,
            a,
            x,
            y,
            sp,
            flags,
            pcode: std::env::var_os("ICICLE_6510_PCODE").is_some(),
        })
    }

    fn step(&mut self, base: &[u8], regs: &[u8; 7], patches: &[(u16, u8)]) -> String {
        let mut mem = base.to_vec();
        for &(addr, byte) in patches {
            mem[usize::from(addr)] = byte;
        }
        self.vm.reset();
        self.vm.cpu.mem.detect_self_modifying_code = false;
        let rwx = perm::READ | perm::WRITE | perm::EXEC | perm::INIT;
        self.vm.cpu.mem.map_memory_len(
            0,
            SPACE as u64,
            Mapping {
                perm: rwx,
                value: 0,
            },
        );
        if let Err(e) = self.vm.cpu.mem.write_bytes(0, &mem, perm::NONE) {
            return format!("write:{e:?}");
        }
        let cpu = &mut self.vm.cpu;
        cpu.write_reg(self.a, regs[0].into());
        cpu.write_reg(self.x, regs[1].into());
        cpu.write_reg(self.y, regs[2].into());
        cpu.write_reg(self.sp, 0x100 | u64::from(regs[3]));
        for (var, bit) in self.flags.iter().zip(FLAG_BITS) {
            cpu.write_reg(*var, u64::from(regs[4] >> bit & 1));
        }
        let pc = u64::from(u16::from_le_bytes([regs[5], regs[6]]));
        cpu.write_pc(pc);
        let exit = match self.vm.step(1) {
            VmExit::InstructionLimit => "ok".to_string(),
            other => format!("{other:?}").replace(' ', ""),
        };
        if self.pcode {
            match icicle_vm::debug::debug_addr(&mut self.vm, pc) {
                Ok(text) => eprintln!("{text}"),
                Err(e) => eprintln!("{pc:#x}: {e}"),
            }
        }
        let cpu = &mut self.vm.cpu;
        let mut line = format!(
            "{exit} {:x} {:x} {:x} {:x} {:x}",
            cpu.read_pc(),
            cpu.read_reg(self.a),
            cpu.read_reg(self.x),
            cpu.read_reg(self.y),
            cpu.read_reg(self.sp)
        );
        for var in &self.flags {
            line += &format!(" {:x}", cpu.read_reg(*var));
        }
        let mut after = vec![0u8; SPACE];
        if let Err(e) = cpu.mem.read_bytes(0, &mut after, perm::NONE) {
            return format!("read:{e:?}");
        }
        for (addr, (old, new)) in mem.iter().zip(&after).enumerate() {
            if old != new {
                line += &format!(" {addr:x}={new:x}");
            }
        }
        line
    }
}

fn serve(machine: &mut Machine, input: &mut impl BufRead, out: &mut impl Write) -> io::Result<()> {
    let mut base = vec![0u8; SPACE];
    let mut kind = [0u8; 1];
    loop {
        match input.read_exact(&mut kind) {
            Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return out.flush(),
            other => other?,
        }
        match kind[0] {
            b'M' => input.read_exact(&mut base)?,
            b'S' => {
                let mut regs = [0u8; 7];
                input.read_exact(&mut regs)?;
                let mut count = [0u8; 2];
                input.read_exact(&mut count)?;
                let mut patches = Vec::new();
                for _ in 0..u16::from_le_bytes(count) {
                    let mut patch = [0u8; 3];
                    input.read_exact(&mut patch)?;
                    patches.push((u16::from_le_bytes([patch[0], patch[1]]), patch[2]));
                }
                writeln!(out, "{}", machine.step(&base, &regs, &patches))?;
            }
            other => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("unknown request {other:#x}"),
                ));
            }
        }
    }
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    let Some(ldefs) = args.get(1) else {
        return Err("usage: icicle-6510 LDEFS [LANGUAGE-ID]".into());
    };
    let language = args.get(2).map_or(LANGUAGE, String::as_str);
    let mut machine = Machine::new(Path::new(ldefs), language)?;
    let stdin = io::stdin();
    let stdout = io::stdout();
    serve(
        &mut machine,
        &mut stdin.lock(),
        &mut BufWriter::new(stdout.lock()),
    )
    .map_err(|e| e.to_string())
}
